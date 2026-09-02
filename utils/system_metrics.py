"""Shared system-level evaluation metrics for MCMC and RL scheduling.

The module deliberately separates raw request telemetry from training reward.
It never treats queue occupancy as an SLA violation or averages per-batch mAP.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Iterable, Sequence

import numpy as np


_POWER_PATTERNS = (
    re.compile(r"\bVDD_IN\s+(\d+(?:\.\d+)?)mW"),
    re.compile(r"\bPOM_5V_IN\s+(\d+(?:\.\d+)?)mW"),
)


def parse_tegrastats_power_mw(line: str) -> float | None:
    """Return instantaneous board input power from a tegrastats line."""
    for pattern in _POWER_PATTERNS:
        match = pattern.search(line)
        if match:
            return float(match.group(1))
    return None


def integrate_power_samples_mj(
    samples: Sequence[tuple[float, float]], idle_power_mw: float = 0.0
) -> float | None:
    """Trapezoidal integral of incremental power. Timestamps are monotonic seconds."""
    if len(samples) < 2:
        return None
    ordered = sorted(samples)
    energy_mj = 0.0
    for (t0, p0), (t1, p1) in zip(ordered, ordered[1:]):
        if t1 <= t0:
            continue
        q0 = max(0.0, p0 - idle_power_mw)
        q1 = max(0.0, p1 - idle_power_mw)
        energy_mj += (q0 + q1) * 0.5 * (t1 - t0)
    return energy_mj


class LocalTegrastatsSampler:
    """Best-effort local Jetson power sampler used by direct MCMC benchmarks."""

    def __init__(self, interval_ms: int = 100):
        self.interval_ms = interval_ms
        self.samples: list[tuple[float, float]] = []
        self.process: subprocess.Popen[str] | None = None
        self.thread: threading.Thread | None = None

    @property
    def available(self) -> bool:
        return shutil.which("tegrastats") is not None

    def start(self) -> bool:
        if not self.available:
            return False
        self.samples = []
        self.process = subprocess.Popen(
            ["tegrastats", "--interval", str(self.interval_ms)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )

        def consume() -> None:
            assert self.process is not None and self.process.stdout is not None
            for line in self.process.stdout:
                power = parse_tegrastats_power_mw(line)
                if power is not None:
                    self.samples.append((time.monotonic(), power))

        self.thread = threading.Thread(target=consume, daemon=True)
        self.thread.start()
        return True

    def stop(self, idle_power_mw: float = 0.0) -> float | None:
        if self.process is None:
            return None
        self.process.terminate()
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
        if self.thread is not None:
            self.thread.join(timeout=2)
        self.process = None
        return integrate_power_samples_mj(self.samples, idle_power_mw)


@dataclass(frozen=True)
class RequestTelemetry:
    request_id: str
    e2e_latency_ms: float
    inference_latency_ms: float
    completed_frames: int
    sla_ms: float
    energy_mj: float | None = None
    node_id: int | None = None
    model_id: int | None = None

    @property
    def completed(self) -> bool:
        return self.completed_frames > 0

    @property
    def sla_violated(self) -> bool:
        return self.completed and self.e2e_latency_ms > self.sla_ms

    def as_dict(self) -> dict[str, object]:
        result = asdict(self)
        result.update(completed=self.completed, sla_violated=self.sla_violated)
        if self.completed and self.energy_mj is not None:
            result["request_energy_per_frame_mj"] = self.energy_mj / self.completed_frames
        else:
            result["request_energy_per_frame_mj"] = None
        return result


class CocoBatchAccumulator:
    """Collect complete COCO batches and evaluate once over the whole trajectory."""

    def __init__(self):
        self.batches: list[tuple[dict[str, object], list[dict[str, object]]]] = []

    def add(self, ground_truth: dict[str, object], detections: list[dict[str, object]]) -> None:
        if not isinstance(ground_truth.get("images"), list) or not isinstance(
            ground_truth.get("annotations"), list
        ):
            raise ValueError("ground_truth must be a COCO dataset")
        if not isinstance(detections, list):
            raise ValueError("detections must be a COCO detection list")
        self.batches.append((ground_truth, detections))

    def evaluate_metrics(
        self, output_dir: str | Path | None = None
    ) -> dict[str, float | int] | None:
        """Return the model-library canonical 12 COCO AP/AR metrics plus counts."""
        if not self.batches:
            return None
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError as exc:
            raise RuntimeError("pycocotools is required for online mAP aggregation") from exc

        merged = {"images": [], "annotations": [], "categories": []}
        merged_detections: list[dict[str, object]] = []
        next_image_id = 1
        next_annotation_id = 1
        categories = None
        for ground_truth, detections in self.batches:
            current_categories = ground_truth.get("categories", [])
            if categories is None:
                categories = current_categories
            elif current_categories != categories:
                raise ValueError("COCO category definitions differ across request batches")
            id_map: dict[int, int] = {}
            for image in ground_truth["images"]:
                old_id = int(image["id"])
                id_map[old_id] = next_image_id
                merged["images"].append(dict(image, id=next_image_id))
                next_image_id += 1
            for annotation in ground_truth["annotations"]:
                old_image_id = int(annotation["image_id"])
                if old_image_id not in id_map:
                    raise ValueError("COCO annotation references an unknown image")
                merged["annotations"].append(
                    dict(annotation, id=next_annotation_id, image_id=id_map[old_image_id])
                )
                next_annotation_id += 1
            for detection in detections:
                old_image_id = int(detection["image_id"])
                if old_image_id not in id_map:
                    raise ValueError("COCO detection references an unknown image")
                merged_detections.append(dict(detection, image_id=id_map[old_image_id]))
        merged["categories"] = categories or []
        coco_gt = COCO()
        coco_gt.dataset = merged
        coco_gt.createIndex()
        if merged_detections:
            coco_dt = coco_gt.loadRes(merged_detections)
        else:
            coco_dt = COCO()
            coco_dt.dataset = {
                "images": merged["images"], "categories": merged["categories"],
                "annotations": [],
            }
            coco_dt.createIndex()
        evaluator = COCOeval(coco_gt, coco_dt, "bbox")
        evaluator.params.imgIds = sorted(image["id"] for image in merged["images"])
        evaluator.params.catIds = sorted(category["id"] for category in merged["categories"])
        evaluator.params.maxDets = [1, 10, 100]
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
        stats = evaluator.stats
        metrics: dict[str, float | int] = {
            "AP50_95": float(stats[0]),
            "AP50": float(stats[1]),
            "AP75": float(stats[2]),
            "AP_small": float(stats[3]),
            "AP_medium": float(stats[4]),
            "AP_large": float(stats[5]),
            "AR_max1": float(stats[6]),
            "AR_max10": float(stats[7]),
            "AR_max100": float(stats[8]),
            "AR_small": float(stats[9]),
            "AR_medium": float(stats[10]),
            "AR_large": float(stats[11]),
            "images": len(merged["images"]),
            "ground_truth_boxes": len(merged["annotations"]),
            "detections": len(merged_detections),
        }
        if output_dir is not None:
            destination = Path(output_dir)
            destination.mkdir(parents=True, exist_ok=True)
            (destination / "ground_truth.coco.json").write_text(json.dumps(merged) + "\n")
            (destination / "detections.coco.json").write_text(json.dumps(merged_detections) + "\n")
            (destination / "metrics.json").write_text(
                json.dumps(metrics, ensure_ascii=False, indent=2) + "\n"
            )
        return metrics

    def evaluate(self, output_dir: str | Path | None = None) -> float | None:
        """Backward-compatible AP50:95 shortcut."""
        metrics = self.evaluate_metrics(output_dir)
        return float(metrics["AP50_95"]) if metrics is not None else None


class SystemMetricsAccumulator:
    """Request-level system metrics shared by the baseline and RL evaluator."""

    def __init__(self, sla_ms: float):
        if not math.isfinite(sla_ms) or sla_ms <= 0:
            raise ValueError("sla_ms must be positive and finite")
        self.sla_ms = float(sla_ms)
        self.requests: list[RequestTelemetry] = []
        self.coco = CocoBatchAccumulator()

    def record(self, telemetry: RequestTelemetry) -> None:
        if telemetry.sla_ms != self.sla_ms:
            raise ValueError("request SLA differs from the locked evaluator SLA")
        if telemetry.e2e_latency_ms < 0 or telemetry.inference_latency_ms < 0:
            raise ValueError("latencies cannot be negative")
        self.requests.append(telemetry)

    def merge(self, other: "SystemMetricsAccumulator") -> None:
        """Append another completed trajectory without reducing it to episode means."""
        if other.sla_ms != self.sla_ms:
            raise ValueError("cannot merge accumulators with different locked SLAs")
        self.requests.extend(other.requests)
        self.coco.batches.extend(other.coco.batches)

    def summary(
        self, coco_output_dir: str | Path | None = None, include_coco: bool = True
    ) -> dict[str, object]:
        completed = [row for row in self.requests if row.completed]
        latencies = [row.e2e_latency_ms for row in completed]
        inference = [row.inference_latency_ms for row in completed]
        frames = sum(row.completed_frames for row in completed)
        energy_rows = [row.energy_mj for row in completed if row.energy_mj is not None]
        energy_complete = bool(completed) and len(energy_rows) == len(completed)
        coco_complete = bool(completed) and len(self.coco.batches) == len(completed)
        sla_violations = int(sum(bool(row.sla_violated) for row in completed))
        online_coco_metrics = (
            self.coco.evaluate_metrics(coco_output_dir)
            if include_coco and coco_complete else None
        )
        online_map = (
            float(online_coco_metrics["AP50_95"])
            if online_coco_metrics is not None else None
        )
        return {
            "requests_total": len(self.requests),
            "requests_completed": len(completed),
            "completed_frames": frames,
            "e2e_mean_ms": float(np.mean(latencies)) if latencies else None,
            "e2e_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "inference_mean_ms": float(np.mean(inference)) if inference else None,
            "sla_ms": self.sla_ms,
            "sla_violations": sla_violations,
            "sla_violation_rate_pct": (
                float(100.0 * sla_violations / len(completed))
                if completed else None
            ),
            "energy_coverage_pct": (
                100.0 * len(energy_rows) / len(completed) if completed else None
            ),
            "energy_mj": float(sum(energy_rows)) if energy_complete else None,
            "energy_per_frame_mj": (
                float(sum(energy_rows)) / frames if energy_complete and frames > 0 else None
            ),
            "coco_coverage_pct": (
                100.0 * len(self.coco.batches) / len(completed) if completed else None
            ),
            "online_map_50_95": online_map,
            "online_coco_metrics": online_coco_metrics,
            "online_map_source": "global_coco_trajectory" if online_map is not None else None,
        }

    def request_rows(self) -> list[dict[str, object]]:
        return [row.as_dict() for row in self.requests]
