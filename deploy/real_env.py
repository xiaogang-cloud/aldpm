"""真实环境适配器：对接三块 Jetson 板子，实现 EnvironmentAdapter 接口"""
import json
import math
import os
import time
import threading
from typing import Dict, Tuple

import numpy as np

from deploy.ssh_client import SSHConnectionPool
from deploy.node_manager import NodeStateFetcher, ModelDeployer, InferenceRunner, RealNodeState
from utils.system_metrics import RequestTelemetry, SystemMetricsAccumulator


class RealDeployEnv:
    """真实部署环境 —— 实现与 SimulationEnv 相同的 get_state / dispatch / tick 接口"""

    def __init__(self, pool: SSHConnectionPool, config: dict):
        self.pool = pool
        self.num_nodes = config.get("num_nodes", 3)
        self.num_models = config.get("num_models", 10)
        self.history_length = config.get("history_length", 8)
        self.max_steps = config.get("max_steps", 1000)
        self.tick_delay = config.get("tick_delay_seconds", 20.0)
        self.kappa = config.get("kappa", 4.0)
        self.alpha = config.get("alpha", 5.0)
        self.beta_cost = config.get("beta_cost", 0.15)
        self.beta_vio = config.get("beta_vio", 0.5)
        self.gamma_pressure = config.get("gamma_pressure", 2.0)
        self.gamma_lat = config.get("gamma_lat", 0.2)
        self.sla_latency_ms = float(config.get("sla_latency_ms", 100.0))
        self.power_sample_interval_ms = int(config.get("power_sample_interval_ms", 100))
        self.energy_reference_mj_per_frame = config.get("energy_reference_mj_per_frame")
        self._frame_arrival_rate = float(config.get("frame_arrival_rate", 30.0))
        self._scheduling_interval_seconds = float(config.get("scheduling_interval_seconds", 0.25))
        self._pressure_window_seconds = float(config.get("pressure_window_seconds", 2.0))
        self._initial_backlog_seconds = float(config.get("initial_backlog_seconds", 1.0))
        self._processing_capacity_ema = float(config.get("processing_capacity_ema", 0.2))
        idle = config.get("idle_power_mw", 0.0)
        if isinstance(idle, dict):
            self._idle_power_mw = {int(key): float(value) for key, value in idle.items()}
        else:
            self._idle_power_mw = {node_id: float(idle) for node_id in range(self.num_nodes)}

        # 必须在 _build_model_catalog 之前读取
        self._workspace_subdir = config.get("workspace_subdir", "vgg-19")
        self._model_catalog_path = config.get("model_catalog_path", None)

        self.step_count = 0
        self.current_pressure = 0.5
        self.model_candidates = self._build_model_catalog()
        self._last_states: Dict[int, RealNodeState] = {}
        self._last_latency_ms = 0.0
        self._last_mAP = 0.0
        self._last_measured_mAP = 0.0
        self._last_detections = 0
        self._pending_dispatch = None
        self.metrics = SystemMetricsAccumulator(self.sla_latency_ms)
        self._performance_matrix = np.zeros((self.num_nodes, 4, 4), dtype=np.float32)

        # 帧级进度追踪
        self.frame_pointer = 0
        self.frames_per_dispatch = config.get("frames_per_dispatch", 100)
        self._node_last_frame: Dict[int, int] = {}
        self._total_video_frames = config.get("total_video_frames", 10000)
        self._processing_rate_fps = self.frames_per_dispatch / self._scheduling_interval_seconds
        self._backlog_frames = self._processing_rate_fps * self._pressure_window_seconds * 0.5
        self._last_backlog_update = time.perf_counter()
        self.current_pressure = self._calculate_pressure()

        # 预热追踪：记录已预热过的 (node_id, model_id) 组合
        self._warmed: set = set()
        self._warmup_thread: threading.Thread | None = None

        self.fetcher = NodeStateFetcher()
        self.runner = InferenceRunner(pool, workspace_subdir=self._workspace_subdir)

    def _build_model_catalog(self) -> np.ndarray:
        if self._model_catalog_path:
            catalog_path = self._model_catalog_path
        else:
            catalog_path = os.path.join(os.path.dirname(__file__), "..", "model_catalog.json")
        with open(catalog_path, "r") as f:
            catalog = json.load(f)
        self._model_names = [m["name"] for m in catalog[: self.num_models]]
        models = [[m["mAP"], m["latency_ms"]] for m in catalog[: self.num_models]]
        return np.array(models, dtype=np.float32)

    def get_state(self) -> Dict[str, np.ndarray]:
        """获取当前三块板子的状态（并行 fetch 所有节点）"""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        node_states = [None] * self.num_nodes
        with ThreadPoolExecutor(max_workers=self.num_nodes) as ex:
            futures = {ex.submit(self.fetcher.fetch, self.pool, nid, self.num_models): nid
                       for nid in range(self.num_nodes)}
            for f in as_completed(futures):
                nid = futures[f]
                rs = f.result()
                node_states[nid] = rs
                self._last_states[nid] = rs

        candidate_features = self.model_candidates.copy()
        candidate_features[:, 1] /= self.sla_latency_ms
        return {
            "gpu_usage": np.array([[s.gpu_usage] for s in node_states], dtype=np.float32),
            "memory_usage": np.array([[s.memory_usage] for s in node_states], dtype=np.float32),
            "bandwidth": np.array([[s.bandwidth] for s in node_states], dtype=np.float32),
            "queue_length": np.array([[s.queue_length] for s in node_states], dtype=np.float32),
            "load_history": np.tile(
                np.array([[s.load_history] for s in node_states], dtype=np.float32),
                (1, self.history_length)
            ),
            "model_candidates": candidate_features,
            "pressure": np.full((self.num_nodes, 1), self.current_pressure, dtype=np.float32),
            "performance_matrix": self._performance_matrix.copy(),
        }

    def reset(self) -> Dict[str, np.ndarray]:
        self.step_count = 0
        self.current_pressure = 0.5
        self.frame_pointer = 0
        self._pending_dispatch = None
        self._warmup_thread = None
        self._last_states = {}
        self._last_latency_ms = 0.0
        self._last_mAP = 0.0
        self._last_measured_mAP = 0.0
        self._last_detections = 0
        self._node_last_frame = {}
        self._performance_matrix = np.zeros((self.num_nodes, 4, 4), dtype=np.float32)
        self._processing_rate_fps = self.frames_per_dispatch / self._scheduling_interval_seconds
        self._backlog_frames = self._processing_rate_fps * self._pressure_window_seconds * 0.5
        self._last_backlog_update = time.perf_counter()
        self.current_pressure = self._calculate_pressure()
        self.metrics = SystemMetricsAccumulator(self.sla_latency_ms)
        return self.get_state()

    def _calculate_pressure(self) -> float:
        capacity = self._processing_rate_fps * self._pressure_window_seconds
        return float(np.clip(self._backlog_frames / max(capacity, 1e-6), 0.0, 1.0))

    def dispatch(self, node_id: int, model_id: int, intensity: float = 1.0):
        """调度推理任务到指定节点，分配帧范围；冷节点/模型立即启动异步预热"""
        # 帧耗尽 → 循环绕回
        if self.frame_pointer >= self._total_video_frames:
            print(f"  >>> 帧已耗尽 (frame={self.frame_pointer})，绕回第0帧继续")
            self.frame_pointer = 0
        frame_start = self.frame_pointer
        frame_end = frame_start + self.frames_per_dispatch
        request_id = f"req_{self.step_count + 1}_{node_id}_{model_id}_{frame_start}"
        request_started = time.perf_counter()
        power_sampling = self.runner.start_power_sampling(
            node_id, request_id, self.power_sample_interval_ms
        )
        self._pending_dispatch = {
            "request_id": request_id,
            "node_id": node_id,
            "model_id": model_id,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "request_started": request_started,
            "power_sampling": power_sampling,
        }
        self._last_mAP = float(self.model_candidates[model_id, 0])
        self._last_catalog_latency_ms = float(self.model_candidates[model_id, 1])
        model_name = self._model_names[model_id]
        print(f"  >>> 调度 M{model_id+1}({model_name}) -> N{node_id} "
              f"帧[{frame_start}-{frame_end}] (mAP={self._last_mAP:.2f})")

        # 冷组合：启动异步预热，在 tick_delay 期间完成
        if (node_id, model_id) not in self._warmed:
            self._warmup_thread = self.runner.warmup_async(node_id, model_name)
            if self._warmup_thread:
                print(f"  异步预热 N{node_id} M{model_id+1} (将在 tick_delay 内完成)")

    def prewarm_all(self):
        """调度前预热所有 3 个节点（并行），用 catalog 中最快的模型"""
        fastest_model = int(np.argmin(self.model_candidates[:, 1]))  # latency_ms 最小的
        model_name = self._model_names[fastest_model]
        print(f"\n  预热水: 3 节点 x M{fastest_model+1}({model_name})")
        threads = []
        for nid in range(self.num_nodes):
            t = self.runner.warmup_async(nid, model_name)
            if t:
                threads.append((nid, t))
        for nid, t in threads:
            t.join(timeout=30)
            self._warmed.add((nid, fastest_model))
        print(f"  预热完成: {len(threads)} 节点\n")

    def tick(self) -> Tuple[Dict[str, np.ndarray], float, bool, Dict[str, float]]:
        """执行一步：等待 tick_delay（预热在期间异步完成）→ 运行推理 → 计算 reward"""
        self.step_count += 1
        done_early = False
        request_telemetry = None
        request_energy_per_frame_mj = None
        power_metadata = {"available": False, "energy_mj": None, "samples": 0}
        if self.tick_delay > 0:
            time.sleep(self.tick_delay)

        # 等异步预热完成（如有）
        if self._warmup_thread is not None:
            self._warmup_thread.join(timeout=30)
            self._warmup_thread = None

        # 如果有待执行的调度，执行推理
        if self._pending_dispatch:
            pending = self._pending_dispatch
            node_id = pending["node_id"]
            model_id = pending["model_id"]
            frame_start = pending["frame_start"]
            frame_end = pending["frame_end"]
            model_name = self._model_names[model_id]
            result = self.runner.run(node_id, model_id, model_name, frame_start, frame_end)
            raw_lat = result.get("latency_ms", 0)
            measured_mAP = result.get("mAP", 0.0)
            detections = result.get("detections", 0)
            frames_processed = int(result.get("frames_processed", 0))
            if pending["power_sampling"]:
                power_metadata = self.runner.stop_power_sampling(
                    node_id, pending["request_id"], self._idle_power_mw.get(node_id, 0.0)
                )
            e2e_latency_ms = (time.perf_counter() - pending["request_started"]) * 1000.0
            self._last_latency_ms = raw_lat if raw_lat > 0 else self._last_catalog_latency_ms
            self._pending_dispatch = None
            if frames_processed > 0:
                self.frame_pointer = frame_start + frames_processed
                self._backlog_frames = max(0.0, self._backlog_frames - frames_processed)
            self._node_last_frame[node_id] = self.frame_pointer
            self._warmed.add((node_id, model_id))
            self._last_measured_mAP = measured_mAP
            self._last_detections = detections
            request_telemetry = RequestTelemetry(
                request_id=pending["request_id"],
                e2e_latency_ms=e2e_latency_ms,
                inference_latency_ms=self._last_latency_ms,
                completed_frames=frames_processed,
                sla_ms=self.sla_latency_ms,
                energy_mj=power_metadata.get("energy_mj"),
                node_id=node_id,
                model_id=model_id,
            )
            self.metrics.record(request_telemetry)
            if request_telemetry.energy_mj is not None and frames_processed > 0:
                request_energy_per_frame_mj = request_telemetry.energy_mj / frames_processed
            normalized_energy = (
                request_energy_per_frame_mj / float(self.energy_reference_mj_per_frame)
                if request_energy_per_frame_mj is not None
                and self.energy_reference_mj_per_frame is not None
                and float(self.energy_reference_mj_per_frame) > 0
                else 0.0
            )
            performance = np.array([
                self._last_latency_ms / self.sla_latency_ms,
                e2e_latency_ms / self.sla_latency_ms,
                normalized_energy,
                measured_mAP,
            ], dtype=np.float32)
            self._performance_matrix[node_id] = np.roll(
                self._performance_matrix[node_id], -1, axis=0
            )
            self._performance_matrix[node_id, -1] = performance
            ground_truth = result.get("coco_ground_truth")
            coco_detections = result.get("coco_detections")
            if isinstance(ground_truth, dict) and isinstance(coco_detections, list):
                self.metrics.coco.add(ground_truth, coco_detections)
            print(
                f"  <<< N{node_id} M{model_id+1} infer={raw_lat:.0f}ms "
                f"e2e={e2e_latency_ms:.0f}ms sla={'VIOL' if request_telemetry.sla_violated else 'OK'} "
                f"det={detections} mAP={measured_mAP:.4f}"
            )
            # 视频帧耗尽 → 提前结束
            if frames_processed == 0:
                print(f"  >>> 视频帧已耗尽 (frame_pointer={self.frame_pointer})，调度结束")
                done_early = True
        else:
            self._last_latency_ms = 0.0

        now = time.perf_counter()
        elapsed_since_backlog_update = max(0.0, now - self._last_backlog_update)
        self._backlog_frames += self._frame_arrival_rate * elapsed_since_backlog_update
        if request_telemetry and request_telemetry.completed_frames > 0:
            observed_rate_fps = request_telemetry.completed_frames / max(
                elapsed_since_backlog_update, 1e-3
            )
            ema = self._processing_capacity_ema
            self._processing_rate_fps = (
                (1.0 - ema) * self._processing_rate_fps + ema * observed_rate_fps
            )
        self._last_backlog_update = now
        self.current_pressure = self._calculate_pressure()

        # 计算 reward（和模拟环境公式一致）
        reward_latency_ms = (
            request_telemetry.e2e_latency_ms if request_telemetry else self._last_latency_ms
        )
        accuracy_utility = self._last_mAP
        accuracy_reward_utility = accuracy_utility * (1.0 - self.current_pressure)
        throughput_utility = 1.0 - min(
            1.0, self._last_latency_ms / self.sla_latency_ms
        )
        pressure_bonus = throughput_utility * self.current_pressure
        latency_cost = min(3.0, reward_latency_ms / self.sla_latency_ms)

        # Cost/Violation 从节点状态计算
        states = list(self._last_states.values()) if self._last_states else []
        max_mem = max((s.memory_usage for s in states), default=0.0)
        max_queue = max((s.queue_length for s in states), default=0.0)
        sla_violated = float(request_telemetry.sla_violated) if request_telemetry else 0.0
        energy_cost = None
        if (
            request_energy_per_frame_mj is not None
            and self.energy_reference_mj_per_frame is not None
            and float(self.energy_reference_mj_per_frame) > 0
        ):
            energy_cost = min(
                3.0, request_energy_per_frame_mj / float(self.energy_reference_mj_per_frame)
            )
        reward_cost = energy_cost if energy_cost is not None else 0.0
        reward_terms = {
            "accuracy": self.kappa * accuracy_reward_utility,
            "pressure_bonus": self.gamma_pressure * pressure_bonus,
            "latency": -self.gamma_lat * latency_cost,
            "energy": -self.beta_cost * reward_cost,
            "sla": -self.beta_vio * sla_violated,
        }
        reward = float(sum(reward_terms.values()))
        done = done_early or self.step_count >= self.max_steps

        aggregate = self.metrics.summary(include_coco=False)
        if power_metadata.get("energy_mj") is None:
            energy_scope = "unavailable"
        elif request_telemetry and self._idle_power_mw.get(request_telemetry.node_id, 0.0) > 0:
            energy_scope = "incremental_VDD_IN"
        else:
            energy_scope = "total_VDD_IN"
        info = {
            "step": float(self.step_count),
            "utility": accuracy_utility,
            "accuracy_utility": accuracy_utility,
            "accuracy_reward_utility": accuracy_reward_utility,
            "pressure_bonus": pressure_bonus,
            "throughput_utility": throughput_utility,
            "latency_cost": latency_cost,
            "energy_cost": reward_cost,
            "violation_cost": sla_violated,
            "reward_terms": reward_terms,
            "cost": reward_cost,
            "cost_source": (
                "normalized_energy_per_frame" if energy_cost is not None else "unavailable"
            ),
            "violation": sla_violated,
            "queue_violation_proxy": max_queue,
            "peak_memory_ratio": max_mem,
            "pressure": self.current_pressure,
            "avg_latency_ms": self._last_latency_ms,
            "inference_latency_ms": self._last_latency_ms,
            "e2e_latency_ms": request_telemetry.e2e_latency_ms if request_telemetry else None,
            "e2e_p95_ms": aggregate["e2e_p95_ms"],
            "sla_ms": self.sla_latency_ms,
            "sla_violated": bool(sla_violated),
            "sla_violation_rate_pct": aggregate["sla_violation_rate_pct"],
            "request_id": request_telemetry.request_id if request_telemetry else None,
            "request_completed": request_telemetry.completed if request_telemetry else False,
            "completed_frames": request_telemetry.completed_frames if request_telemetry else 0,
            "request_energy_mj": request_telemetry.energy_mj if request_telemetry else None,
            "energy_per_frame_mj": request_energy_per_frame_mj,
            "aggregate_energy_per_frame_mj": aggregate["energy_per_frame_mj"],
            "power_samples": power_metadata.get("samples", 0),
            "energy_scope": energy_scope,
            "backlog_frames": self._backlog_frames,
            "measured_mAP": self._last_measured_mAP,
            "online_map_50_95": aggregate["online_map_50_95"],
            "online_map_source": aggregate["online_map_source"],
            "detections": self._last_detections,
            "frame_pointer": self.frame_pointer,
            "node_last_frame": dict(self._node_last_frame),
        }

        return self.get_state(), reward, done, info

    def evaluation_summary(self, coco_output_dir: str | None = None) -> dict:
        """Return the locked four system metrics for the completed trajectory."""
        return self.metrics.summary(coco_output_dir)
