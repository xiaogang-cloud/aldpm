from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np


@dataclass(frozen=True)
class CompressionMetrics:
    """The four terminal objectives used by the paper's compression search."""

    map_50_95: float
    latency_ms: float
    flops_g: float
    peak_memory_mib: float
    synthetic: bool = False
    checkpoint_path: str | None = None

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> "CompressionMetrics":
        aliases = {
            "map_50_95": ("map_50_95", "AP50_95", "mAP"),
            "latency_ms": ("latency_ms", "inference_latency_ms", "mean_latency_ms"),
            "flops_g": ("flops_g", "GFLOPs", "gflops"),
            "peak_memory_mib": ("peak_memory_mib", "memory_mib", "peak_gpu_allocated_mib"),
        }
        parsed: dict[str, object] = {}
        for target, candidates in aliases.items():
            for source in candidates:
                if source in value:
                    parsed[target] = float(value[source])
                    break
            else:
                raise ValueError(f"probe result is missing {target!r}")
        parsed["synthetic"] = bool(value.get("synthetic", False))
        parsed["checkpoint_path"] = (
            str(value["checkpoint_path"]) if value.get("checkpoint_path") is not None else None
        )
        result = cls(**parsed)
        result.validate()
        return result

    def validate(self) -> None:
        values = np.asarray(
            [self.map_50_95, self.latency_ms, self.flops_g, self.peak_memory_mib],
            dtype=np.float64,
        )
        if not np.isfinite(values).all():
            raise ValueError("probe metrics must be finite")
        if not 0.0 <= self.map_50_95 <= 1.0:
            raise ValueError("map_50_95 must be in [0, 1]")
        if (values[1:] <= 0).any():
            raise ValueError("latency, FLOPs, and memory must be positive")

    def reward_vector(self, baseline: "CompressionMetrics") -> np.ndarray:
        """Paper Eq. (10-11): [accuracy, -FLOPs ratio, -latency ratio, -memory ratio]."""
        baseline.validate()
        return np.asarray(
            [
                self.map_50_95,
                -self.flops_g / baseline.flops_g,
                -self.latency_ms / baseline.latency_ms,
                -self.peak_memory_mib / baseline.peak_memory_mib,
            ],
            dtype=np.float32,
        )

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class Constraints:
    max_latency_ms: float | None = None
    max_flops_g: float | None = None
    max_peak_memory_mib: float | None = None
    min_map_50_95: float | None = None

    def violations(self, metrics: CompressionMetrics) -> dict[str, float]:
        checks = {
            "latency_ms": (metrics.latency_ms, self.max_latency_ms, "max"),
            "flops_g": (metrics.flops_g, self.max_flops_g, "max"),
            "peak_memory_mib": (metrics.peak_memory_mib, self.max_peak_memory_mib, "max"),
            "map_50_95": (metrics.map_50_95, self.min_map_50_95, "min"),
        }
        result: dict[str, float] = {}
        for name, (actual, limit, direction) in checks.items():
            if limit is None:
                continue
            if direction == "max":
                result[name] = max(0.0, actual / limit - 1.0)
            else:
                result[name] = max(0.0, limit / max(actual, 1e-12) - 1.0)
        return result

    def feasible(self, metrics: CompressionMetrics) -> bool:
        return not any(value > 0 for value in self.violations(metrics).values())
