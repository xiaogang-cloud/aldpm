"""Aggregate direct MCMC request telemetry with the same evaluator as RL."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from utils.system_metrics import RequestTelemetry, SystemMetricsAccumulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path,
                        help="JSONL with one completed/failed request per line")
    parser.add_argument("--sla-ms", required=True, type=float)
    parser.add_argument("--output", type=Path, default=Path("MCMC/outputs/system_metrics.json"))
    parser.add_argument("--coco-output-dir", type=Path,
                        default=Path("MCMC/outputs/online_coco"))
    args = parser.parse_args()
    evaluator = SystemMetricsAccumulator(args.sla_ms)
    for line_number, line in enumerate(args.events.read_text().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            evaluator.record(RequestTelemetry(
                request_id=str(row["request_id"]),
                e2e_latency_ms=float(row["e2e_latency_ms"]),
                inference_latency_ms=float(row.get("inference_latency_ms", 0.0)),
                completed_frames=int(row.get("completed_frames", 0)),
                sla_ms=args.sla_ms,
                energy_mj=(float(row["energy_mj"]) if row.get("energy_mj") is not None else None),
                node_id=(int(row["node_id"]) if row.get("node_id") is not None else None),
                model_id=(int(row["model_id"]) if row.get("model_id") is not None else None),
            ))
            ground_truth = row.get("coco_ground_truth")
            detections = row.get("coco_detections")
            if ground_truth is None and row.get("coco_ground_truth_path"):
                ground_truth = json.loads(Path(row["coco_ground_truth_path"]).read_text())
            if detections is None and row.get("coco_detections_path"):
                detections = json.loads(Path(row["coco_detections_path"]).read_text())
            if isinstance(ground_truth, dict) and isinstance(detections, list):
                evaluator.coco.add(ground_truth, detections)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid event at line {line_number}: {exc}") from exc
    result = evaluator.summary(args.coco_output_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
