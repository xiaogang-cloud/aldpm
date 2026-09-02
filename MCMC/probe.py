from __future__ import annotations

from abc import ABC, abstractmethod
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
from typing import Sequence

import numpy as np

from .metrics import CompressionMetrics


class CompressionProbe(ABC):
    """Evaluate one complete layerwise strategy on the target board."""

    @abstractmethod
    def evaluate(self, strategy: Sequence[dict[str, object]], episode: int) -> CompressionMetrics:
        raise NotImplementedError


class CommandProbe(CompressionProbe):
    """Slow but general subprocess protocol for physical pruning/validation/profiling.

    The command receives ``--request-json PATH --result-json PATH``. It must build a
    fresh candidate, run validation and batch-1 board profiling, then atomically write
    the four metrics consumed by :class:`CompressionMetrics`.
    """

    def __init__(self, command: str, work_dir: str | Path, timeout_seconds: int = 86400):
        self.command = shlex.split(command)
        if not self.command:
            raise ValueError("probe command cannot be empty")
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.timeout_seconds = timeout_seconds

    def evaluate(self, strategy: Sequence[dict[str, object]], episode: int) -> CompressionMetrics:
        digest = hashlib.sha256(json.dumps(strategy, sort_keys=True).encode()).hexdigest()[:16]
        run_dir = self.work_dir / f"episode_{episode:05d}_{digest}"
        run_dir.mkdir(parents=True, exist_ok=False)
        request = run_dir / "request.json"
        result = run_dir / "result.json"
        request.write_text(json.dumps({"episode": episode, "strategy": list(strategy)}, indent=2) + "\n")
        completed = subprocess.run(
            self.command + ["--request-json", str(request), "--result-json", str(result)],
            cwd=run_dir,
            text=True,
            capture_output=True,
            timeout=self.timeout_seconds,
        )
        (run_dir / "probe.stdout.log").write_text(completed.stdout)
        (run_dir / "probe.stderr.log").write_text(completed.stderr)
        if completed.returncode:
            raise RuntimeError(f"probe failed in {run_dir} with exit code {completed.returncode}")
        if not result.exists():
            raise RuntimeError(f"probe did not create {result}")
        metrics = CompressionMetrics.from_mapping(json.loads(result.read_text()))
        if metrics.synthetic:
            raise ValueError("CommandProbe refuses synthetic results")
        if metrics.checkpoint_path is None:
            raise ValueError("physical probe result must include checkpoint_path")
        checkpoint = Path(metrics.checkpoint_path)
        if not checkpoint.is_absolute():
            checkpoint = (run_dir / checkpoint).resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(f"probe checkpoint does not exist: {checkpoint}")
        metrics = CompressionMetrics(
            metrics.map_50_95, metrics.latency_ms, metrics.flops_g,
            metrics.peak_memory_mib, False, str(checkpoint),
        )
        return metrics


class SyntheticProbe(CompressionProbe):
    """Deterministic smoke-test backend. Its output must never be reported as an experiment."""

    def __init__(self, baseline: CompressionMetrics):
        self.baseline = baseline

    def evaluate(self, strategy: Sequence[dict[str, object]], episode: int) -> CompressionMetrics:
        ratios = np.asarray([float(row["prune_ratio"]) for row in strategy])
        compression = float(ratios.mean()) if ratios.size else 0.0
        roughness = float(ratios.std()) if ratios.size else 0.0
        return CompressionMetrics(
            map_50_95=max(0.0, self.baseline.map_50_95 - 0.18 * compression**2 - 0.03 * roughness),
            latency_ms=self.baseline.latency_ms * (1.0 - 0.48 * compression),
            flops_g=self.baseline.flops_g * (1.0 - 0.68 * compression),
            peak_memory_mib=self.baseline.peak_memory_mib * (1.0 - 0.35 * compression),
            synthetic=True,
            checkpoint_path=None,
        )
