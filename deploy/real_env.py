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


class RealDeployEnv:
    """真实部署环境 —— 实现与 SimulationEnv 相同的 get_state / dispatch / tick 接口"""

    def __init__(self, pool: SSHConnectionPool, config: dict):
        self.pool = pool
        self.num_nodes = config.get("num_nodes", 3)
        self.num_models = config.get("num_models", 10)
        self.history_length = config.get("history_length", 8)
        self.max_steps = config.get("max_steps", 1000)
        self.tick_delay = config.get("tick_delay_seconds", 20.0)
        self.kappa = config.get("kappa", 2.0)
        self.alpha = config.get("alpha", 5.0)
        self.beta_cost = config.get("beta_cost", 0.3)
        self.beta_vio = config.get("beta_vio", 0.5)
        self.gamma_pressure = config.get("gamma_pressure", 12.0)
        self.gamma_lat = config.get("gamma_lat", 4.0)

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
        self._pending_dispatch = None  # (node_id, model_id, frame_start, frame_end)

        # 帧级进度追踪
        self.frame_pointer = 0
        self.frames_per_dispatch = config.get("frames_per_dispatch", 100)
        self._node_last_frame: Dict[int, int] = {}
        self._total_video_frames = config.get("total_video_frames", 10000)
        self._frame_arrival_rate = config.get("frame_arrival_rate", 30.0)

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

        return {
            "gpu_usage": np.array([[s.gpu_usage] for s in node_states], dtype=np.float32),
            "memory_usage": np.array([[s.memory_usage] for s in node_states], dtype=np.float32),
            "bandwidth": np.array([[s.bandwidth] for s in node_states], dtype=np.float32),
            "queue_length": np.array([[s.queue_length] for s in node_states], dtype=np.float32),
            "load_history": np.tile(
                np.array([[s.load_history] for s in node_states], dtype=np.float32),
                (1, self.history_length)
            ),
            "model_candidates": self.model_candidates.copy(),
            "pressure": np.full((self.num_nodes, 1), self.current_pressure, dtype=np.float32),
            "performance_matrix": np.zeros((self.num_nodes, 4, 4), dtype=np.float32),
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
        self._node_last_frame = {}
        return self.get_state()

    def dispatch(self, node_id: int, model_id: int, intensity: float = 1.0):
        """调度推理任务到指定节点，分配帧范围；冷节点/模型立即启动异步预热"""
        # 帧耗尽 → 循环绕回
        if self.frame_pointer >= self._total_video_frames:
            print(f"  >>> 帧已耗尽 (frame={self.frame_pointer})，绕回第0帧继续")
            self.frame_pointer = 0
        frame_start = self.frame_pointer
        frame_end = frame_start + self.frames_per_dispatch
        self._pending_dispatch = (node_id, model_id, frame_start, frame_end)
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
        if self.tick_delay > 0:
            time.sleep(self.tick_delay)

        # 等异步预热完成（如有）
        if self._warmup_thread is not None:
            self._warmup_thread.join(timeout=30)
            self._warmup_thread = None

        # pressure = 帧积压比例
        remaining = max(0, self._total_video_frames - self.frame_pointer)
        capacity = self._frame_arrival_rate * self.tick_delay * 3
        self.current_pressure = float(np.clip(remaining / max(1, capacity), 0.0, 1.0))

        # 如果有待执行的调度，执行推理
        if self._pending_dispatch:
            node_id, model_id, frame_start, frame_end = self._pending_dispatch
            model_name = self._model_names[model_id]
            result = self.runner.run(node_id, model_id, model_name, frame_start, frame_end)
            raw_lat = result.get("latency_ms", 0)
            measured_mAP = result.get("mAP", 0.0)
            detections = result.get("detections", 0)
            self._last_latency_ms = raw_lat if raw_lat > 0 else self._last_catalog_latency_ms
            self._pending_dispatch = None
            self.frame_pointer = frame_end
            self._node_last_frame[node_id] = frame_end
            self._warmed.add((node_id, model_id))
            self._last_measured_mAP = measured_mAP
            self._last_detections = detections
            print(f"  <<< N{node_id} M{model_id+1} lat={raw_lat:.0f}ms det={detections} mAP={measured_mAP:.4f}")
            # 视频帧耗尽 → 提前结束
            if result.get("frames_processed", 0) == 0:
                print(f"  >>> 视频帧已耗尽 (frame_pointer={self.frame_pointer})，调度结束")
                done_early = True
        else:
            self._last_latency_ms = 0.0

        # 计算 reward（和模拟环境公式一致）
        avg_u = self._last_mAP * (1.0 + max(self.current_pressure, 0.1)) * math.exp(
            -self.alpha * self._last_latency_ms / 1000.0
        )
        reward = (
            self.kappa * avg_u
            + self.gamma_pressure * self._last_mAP * self.current_pressure
            - self.gamma_lat * (1.0 - self.current_pressure) * (self._last_latency_ms / 100.0)
        )

        # Cost/Violation 从节点状态计算
        states = list(self._last_states.values()) if self._last_states else []
        max_mem = max((s.memory_usage for s in states), default=0.0)
        max_queue = max((s.queue_length for s in states), default=0.0)
        reward -= self.beta_cost * max_mem + self.beta_vio * max_queue

        reward = float(reward)
        done = done_early or self.step_count >= self.max_steps

        info = {
            "step": float(self.step_count),
            "utility": avg_u,
            "cost": max_mem,
            "violation": max_queue,
            "pressure": self.current_pressure,
            "avg_latency_ms": self._last_latency_ms,
            "measured_mAP": self._last_measured_mAP,
            "detections": self._last_detections,
            "frame_pointer": self.frame_pointer,
            "node_last_frame": dict(self._node_last_frame),
        }

        return self.get_state(), reward, done, info
