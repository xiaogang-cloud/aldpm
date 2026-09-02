"""Request-level simulator aligned with :mod:`deploy.real_env`.

The simulator is deliberately lightweight: it is fast enough for PPO training on
CPU, while exposing the same state keys and request-level info fields as the
Jetson environment.  All latency and power values are synthetic and must be
recalibrated from target-board profiling before formal deployment.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
from typing import Dict, Tuple

import numpy as np

from utils.system_metrics import RequestTelemetry, SystemMetricsAccumulator


@dataclass
class SimulationConfig:
    num_nodes: int = 3
    history_length: int = 8
    max_steps: int = 1000
    seed: int = 1
    num_models: int = 10
    process_count: int = 4
    pressure_change_std: float = 0.25
    # Calibrated so accuracy, latency and energy remain comparable on the
    # synthetic Orin profile. These are priors until board profiling replaces
    # them with measured scales.
    kappa: float = 4.0
    alpha: float = 5.0
    beta_cost: float = 0.15
    beta_vio: float = 0.5
    gamma_pressure: float = 2.0
    gamma_lat: float = 0.2
    heterogeneous_nodes: bool = False
    tick_delay_seconds: float = 0.0
    frames_per_dispatch: int = 10
    sla_latency_ms: float = 200.0
    model_catalog_path: str | None = None
    profile: str = "domain_randomized"
    # Synthetic priors. Replace/calibrate these from the real-board profile.
    node_speed_min: float = 0.75
    node_speed_max: float = 1.35
    bandwidth_min: float = 0.45
    bandwidth_max: float = 1.0
    cold_start_min_ms: float = 20.0
    cold_start_max_ms: float = 120.0
    transfer_base_ms: float = 4.0
    queue_delay_scale_ms: float = 80.0
    board_power_min_mw: float = 7000.0
    board_power_max_mw: float = 15000.0
    energy_reference_mj_per_frame: float = 100.0
    frame_arrival_rate: float = 30.0
    scheduling_interval_seconds: float = 0.05
    pressure_window_seconds: float = 2.0
    initial_backlog_seconds: float = 1.0
    arrival_multiplier_min: float = 0.5
    low_arrival_multiplier_max: float = 1.5
    high_arrival_multiplier_min: float = 3.5
    arrival_multiplier_max: float = 5.0
    balanced_pressure_curriculum: bool = True
    pressure_curriculum_bins: int = 5
    processing_capacity_ema: float = 0.2

    def __post_init__(self) -> None:
        if self.profile not in {"homogeneous", "domain_randomized"}:
            raise ValueError("profile must be 'homogeneous' or 'domain_randomized'")
        if self.num_nodes < 1 or self.num_models < 1 or self.history_length < 1:
            raise ValueError("num_nodes, num_models and history_length must be positive")
        if self.sla_latency_ms <= 0 or self.frames_per_dispatch < 1:
            raise ValueError("sla_latency_ms and frames_per_dispatch must be positive")
        if self.energy_reference_mj_per_frame <= 0:
            raise ValueError("energy_reference_mj_per_frame must be positive")
        if min(self.frame_arrival_rate, self.scheduling_interval_seconds,
               self.pressure_window_seconds) <= 0:
            raise ValueError("arrival rate, scheduling interval and pressure window must be positive")
        if not 0 < self.processing_capacity_ema <= 1:
            raise ValueError("processing_capacity_ema must be in (0, 1]")
        if not (
            0 < self.arrival_multiplier_min <= self.low_arrival_multiplier_max
            < self.high_arrival_multiplier_min <= self.arrival_multiplier_max
        ):
            raise ValueError("low/high arrival multiplier ranges must be positive and ordered")
        if self.pressure_curriculum_bins < 2:
            raise ValueError("pressure_curriculum_bins must be at least 2")


class SimulationEnv:
    """Fast request simulator with the same public API as ``RealDeployEnv``."""

    def __init__(self, config: SimulationConfig | None = None):
        self.config = config or SimulationConfig()
        self.num_nodes = self.config.num_nodes
        self.num_models = self.config.num_models
        self.history_length = self.config.history_length
        self.max_steps = self.config.max_steps
        self.rng = np.random.default_rng(self.config.seed)
        self.model_candidates = self._load_model_catalog()
        self._model_memory_ratio = self._build_model_memory_ratios()
        self._pending_dispatch: dict[str, float | int] | None = None
        self._episode_index = -1
        self.reset()

    def _load_model_catalog(self) -> np.ndarray:
        path = Path(self.config.model_catalog_path) if self.config.model_catalog_path else Path("model_catalog.json")
        if not path.is_file():
            raise FileNotFoundError(f"model catalog does not exist: {path}")
        try:
            catalog = json.loads(path.read_text())
            rows = []
            for row in catalog:
                latency = row.get("latency_ms")
                if latency is None:
                    latency = row.get("simulation_latency_ms")
                rows.append([float(row["mAP"]), float(latency)])
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid model catalog {path}: {exc}") from exc
        if len(rows) < self.num_models:
            raise ValueError(
                f"model catalog {path} has {len(rows)} rows; {self.num_models} required"
            )
        values = np.asarray(rows[: self.num_models], dtype=np.float32)
        if not np.isfinite(values).all() or (values[:, 1] <= 0).any():
            raise ValueError(f"model catalog {path} contains invalid AP/latency values")
        return values

    def _build_model_memory_ratios(self) -> np.ndarray:
        latency = self.model_candidates[:, 1].astype(np.float64)
        span = max(float(np.ptp(latency)), 1e-6)
        return (0.35 + 0.45 * (latency - float(latency.min())) / span).astype(np.float32)

    def _sample_episode_hardware(self) -> None:
        randomized = self.config.profile == "domain_randomized"
        heterogeneous = randomized or self.config.heterogeneous_nodes
        if heterogeneous:
            self._node_speed = self.rng.uniform(
                self.config.node_speed_min, self.config.node_speed_max, self.num_nodes
            )
            self._board_power_mw = self.rng.uniform(
                self.config.board_power_min_mw, self.config.board_power_max_mw, self.num_nodes
            )
            self._base_bandwidth = self.rng.uniform(
                self.config.bandwidth_min, self.config.bandwidth_max, self.num_nodes
            )
        else:
            self._node_speed = np.ones(self.num_nodes, dtype=np.float64)
            self._board_power_mw = np.full(
                self.num_nodes,
                (self.config.board_power_min_mw + self.config.board_power_max_mw) / 2.0,
            )
            self._base_bandwidth = np.full(self.num_nodes, 0.8)

    def reset(self) -> Dict[str, np.ndarray]:
        self._episode_index += 1
        self.step_count = 0
        self._pending_dispatch = None
        self._sample_episode_hardware()
        self._gpu = self.rng.uniform(0.03, 0.18, self.num_nodes)
        self._memory = self.rng.uniform(0.08, 0.22, self.num_nodes)
        self._bandwidth = self._base_bandwidth.copy()
        self._queue = self.rng.uniform(0.0, 0.08, self.num_nodes)
        self._processing_rate_fps = (
            self.config.frames_per_dispatch / self.config.scheduling_interval_seconds
        )
        if self.config.profile == "domain_randomized":
            if self.config.balanced_pressure_curriculum:
                # Stratify episodes instead of sampling a mostly-low mixture.
                # Five bins expose distinct operating regions where different
                # catalog models can be optimal, rather than teaching a binary
                # high-quality/fastest switch only.
                bins = self.config.pressure_curriculum_bins
                bin_index = self._episode_index % bins
                pressure_min, pressure_max = 0.05, 0.95
                pressure_width = (pressure_max - pressure_min) / bins
                initial_pressure = float(self.rng.uniform(
                    pressure_min + bin_index * pressure_width,
                    pressure_min + (bin_index + 1) * pressure_width,
                ))
                arrival_width = (
                    self.config.arrival_multiplier_max
                    - self.config.arrival_multiplier_min
                ) / bins
                self._episode_arrival_multiplier = float(self.rng.uniform(
                    self.config.arrival_multiplier_min + bin_index * arrival_width,
                    self.config.arrival_multiplier_min + (bin_index + 1) * arrival_width,
                ))
            else:
                self._episode_arrival_multiplier = float(self.rng.uniform(
                    self.config.arrival_multiplier_min, self.config.arrival_multiplier_max
                ))
                initial_pressure = float(self.rng.uniform(0.1, 0.9))
        else:
            self._episode_arrival_multiplier = 1.0
            initial_pressure = 0.5
        self._backlog_frames = (
            self._processing_rate_fps * self.config.pressure_window_seconds * initial_pressure
        )
        self.current_pressure = self._calculate_pressure()
        self._load_history = np.repeat(self._gpu[:, None], self.history_length, axis=1)
        self._performance_matrix = np.zeros((self.num_nodes, 4, 4), dtype=np.float32)
        self._warmed: set[tuple[int, int]] = set()
        self._last_latency_ms = 0.0
        self._last_e2e_latency_ms = 0.0
        self._last_mAP = 0.0
        self.metrics = SystemMetricsAccumulator(self.config.sla_latency_ms)
        return self.get_state()

    def _calculate_pressure(self) -> float:
        capacity = self._processing_rate_fps * self.config.pressure_window_seconds
        return float(np.clip(self._backlog_frames / capacity, 0.0, 1.0))

    def get_state(self) -> Dict[str, np.ndarray]:
        candidate_features = self.model_candidates.copy()
        candidate_features[:, 1] /= self.config.sla_latency_ms
        return {
            "gpu_usage": self._gpu.astype(np.float32)[:, None],
            "memory_usage": self._memory.astype(np.float32)[:, None],
            "bandwidth": self._bandwidth.astype(np.float32)[:, None],
            "queue_length": self._queue.astype(np.float32)[:, None],
            "load_history": self._load_history.astype(np.float32).copy(),
            "model_candidates": candidate_features,
            "pressure": np.full((self.num_nodes, 1), self.current_pressure, dtype=np.float32),
            "performance_matrix": self._performance_matrix.copy(),
        }

    def dispatch(self, node_id: int, model_id: int = 0, intensity: float = 1.0) -> None:
        if self._pending_dispatch is not None:
            raise RuntimeError("tick must be called before dispatching another request")
        if not 0 <= int(node_id) < self.num_nodes:
            raise IndexError("node_id out of range")
        if not 0 <= int(model_id) < self.num_models:
            raise IndexError("model_id out of range")
        if not math.isfinite(float(intensity)) or float(intensity) <= 0:
            raise ValueError("intensity must be positive and finite")
        self._pending_dispatch = {
            "node_id": int(node_id),
            "model_id": int(model_id),
            "intensity": float(intensity),
            "request_id": f"sim_{self._episode_index}_{self.step_count + 1}",
        }

    def _advance_background_load(self) -> None:
        randomized = self.config.profile == "domain_randomized"
        noise_scale = 0.055 if randomized else 0.018
        self._gpu = np.clip(0.86 * self._gpu + self.rng.normal(0.04, noise_scale, self.num_nodes), 0, 1)
        self._memory = np.clip(0.94 * self._memory + self.rng.normal(0.012, noise_scale / 3, self.num_nodes), 0, 1)
        self._queue = np.clip(0.72 * self._queue + self.rng.normal(0.025, noise_scale, self.num_nodes), 0, 1)
        self._bandwidth = np.clip(
            0.90 * self._bandwidth + 0.10 * self._base_bandwidth + self.rng.normal(0, noise_scale, self.num_nodes),
            0.05,
            1.0,
        )

    def tick(self) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, object]]:
        self.step_count += 1
        if self.config.tick_delay_seconds > 0:
            time.sleep(self.config.tick_delay_seconds)
        self._advance_background_load()
        arrival_multiplier = (
            float(self.rng.lognormal(0.0, self.config.pressure_change_std))
            if self.config.profile == "domain_randomized" else 1.0
        )
        elapsed_seconds = self.config.scheduling_interval_seconds

        telemetry = None
        request_energy_per_frame_mj = None
        completed_frames = 0
        model_id = None
        node_id = None
        if self._pending_dispatch is not None:
            pending = self._pending_dispatch
            node_id = int(pending["node_id"])
            model_id = int(pending["model_id"])
            intensity = float(pending["intensity"])
            base_latency_ms = float(self.model_candidates[model_id, 1])
            inference_latency_ms = base_latency_ms * float(self._node_speed[node_id]) * (
                1.0 + 0.65 * self._gpu[node_id] + 0.40 * self._queue[node_id]
            )
            transfer_ms = self.config.transfer_base_ms / max(float(self._bandwidth[node_id]), 0.05)
            queue_delay_ms = self.config.queue_delay_scale_ms * float(self._queue[node_id])
            cold_start_ms = 0.0
            if (node_id, model_id) not in self._warmed:
                cold_start_ms = float(self.rng.uniform(
                    self.config.cold_start_min_ms, self.config.cold_start_max_ms
                ))
            jitter = float(self.rng.lognormal(mean=0.0, sigma=0.08))
            e2e_latency_ms = max(
                inference_latency_ms,
                (inference_latency_ms + transfer_ms + queue_delay_ms + cold_start_ms) * jitter,
            )
            elapsed_seconds = max(
                self.config.scheduling_interval_seconds, e2e_latency_ms / 1000.0
            )
            completed_frames = max(1, int(round(self.config.frames_per_dispatch * intensity)))
            energy_mj = float(self._board_power_mw[node_id]) * e2e_latency_ms / 1000.0
            request_energy_per_frame_mj = energy_mj / completed_frames
            telemetry = RequestTelemetry(
                request_id=str(pending["request_id"]),
                e2e_latency_ms=e2e_latency_ms,
                inference_latency_ms=inference_latency_ms,
                completed_frames=completed_frames,
                sla_ms=self.config.sla_latency_ms,
                energy_mj=energy_mj,
                node_id=node_id,
                model_id=model_id,
            )
            self.metrics.record(telemetry)
            self._last_latency_ms = inference_latency_ms
            self._last_e2e_latency_ms = e2e_latency_ms
            self._last_mAP = float(self.model_candidates[model_id, 0])
            self._warmed.add((node_id, model_id))
            added_load = min(0.75, base_latency_ms / 180.0 * intensity)
            self._gpu[node_id] = np.clip(self._gpu[node_id] + added_load, 0, 1)
            self._memory[node_id] = np.clip(
                self._memory[node_id] + float(self._model_memory_ratio[model_id]) * 0.35, 0, 1
            )
            self._queue[node_id] = np.clip(
                self._queue[node_id] + max(0.0, e2e_latency_ms / self.config.sla_latency_ms - 0.7) * 0.25,
                0,
                1,
            )
            perf = np.array([
                inference_latency_ms / max(self.config.sla_latency_ms, 1.0),
                e2e_latency_ms / max(self.config.sla_latency_ms, 1.0),
                request_energy_per_frame_mj / self.config.energy_reference_mj_per_frame,
                self._last_mAP,
            ], dtype=np.float32)
            self._performance_matrix[node_id] = np.roll(self._performance_matrix[node_id], -1, axis=0)
            self._performance_matrix[node_id, -1] = perf
            self._pending_dispatch = None
        else:
            inference_latency_ms = 0.0
            e2e_latency_ms = None

        arrived_frames = (
            self.config.frame_arrival_rate
            * elapsed_seconds
            * self._episode_arrival_multiplier
            * arrival_multiplier
        )
        self._backlog_frames = max(
            0.0, self._backlog_frames + arrived_frames - completed_frames
        )
        if completed_frames > 0:
            observed_rate_fps = completed_frames / elapsed_seconds
            ema = self.config.processing_capacity_ema
            self._processing_rate_fps = (
                (1.0 - ema) * self._processing_rate_fps + ema * observed_rate_fps
            )

        self.current_pressure = self._calculate_pressure()

        self._load_history = np.roll(self._load_history, -1, axis=1)
        self._load_history[:, -1] = self._gpu

        accuracy_utility = self._last_mAP
        accuracy_reward_utility = accuracy_utility * (1.0 - self.current_pressure)
        throughput_utility = 1.0 - min(
            1.0, self._last_latency_ms / self.config.sla_latency_ms
        )
        pressure_bonus = throughput_utility * self.current_pressure
        latency_cost = min(3.0, self._last_e2e_latency_ms / self.config.sla_latency_ms)
        peak_memory = float(np.max(self._memory))
        violation = float(telemetry.sla_violated) if telemetry else 0.0
        energy_cost = (
            min(3.0, float(request_energy_per_frame_mj) / self.config.energy_reference_mj_per_frame)
            if request_energy_per_frame_mj is not None else 0.0
        )
        reward_terms = {
            "accuracy": self.config.kappa * accuracy_reward_utility,
            "pressure_bonus": self.config.gamma_pressure * pressure_bonus,
            "latency": -self.config.gamma_lat * latency_cost,
            "energy": -self.config.beta_cost * energy_cost,
            "sla": -self.config.beta_vio * violation,
        }
        reward = float(sum(reward_terms.values()))
        aggregate = self.metrics.summary(include_coco=False)
        done = self.step_count >= self.max_steps
        info: Dict[str, object] = {
            "step": float(self.step_count),
            "utility": float(accuracy_utility),
            "accuracy_utility": float(accuracy_utility),
            "accuracy_reward_utility": float(accuracy_reward_utility),
            "pressure_bonus": float(pressure_bonus),
            "throughput_utility": float(throughput_utility),
            "latency_cost": float(latency_cost),
            "energy_cost": float(energy_cost),
            "violation_cost": float(violation),
            "reward_terms": reward_terms,
            "cost": energy_cost,
            "cost_source": "normalized_energy_per_frame",
            "violation": violation,
            "queue_violation_proxy": float(np.max(self._queue)),
            "peak_memory_ratio": peak_memory,
            "pressure": self.current_pressure,
            "avg_latency_ms": float(self._last_latency_ms),
            "inference_latency_ms": float(inference_latency_ms),
            "e2e_latency_ms": e2e_latency_ms,
            "e2e_p95_ms": aggregate["e2e_p95_ms"],
            "sla_ms": self.config.sla_latency_ms,
            "sla_violated": bool(violation),
            "sla_violation_rate_pct": aggregate["sla_violation_rate_pct"],
            "request_id": telemetry.request_id if telemetry else None,
            "request_completed": telemetry.completed if telemetry else False,
            "completed_frames": telemetry.completed_frames if telemetry else 0,
            "request_energy_mj": telemetry.energy_mj if telemetry else None,
            "energy_per_frame_mj": request_energy_per_frame_mj,
            "aggregate_energy_per_frame_mj": aggregate["energy_per_frame_mj"],
            "energy_scope": "synthetic_simulation",
            "backlog_frames": float(self._backlog_frames),
            "measured_mAP": self._last_mAP,
            "online_map_50_95": None,
            "online_map_source": None,
            "detections": 0,
            "model_id": model_id,
            "node_id": node_id,
        }
        return self.get_state(), float(reward), done, info

    def evaluation_summary(self, coco_output_dir: str | None = None) -> dict[str, object]:
        result = self.metrics.summary(include_coco=False)
        result["metric_scope"] = "synthetic_simulation"
        return result
