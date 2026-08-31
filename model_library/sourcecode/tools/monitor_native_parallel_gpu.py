#!/usr/bin/env python3
"""Record actual GPU utilization during the requested nine-model validation."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time

ap = argparse.ArgumentParser()
ap.add_argument("--portfolio", type=Path, required=True)
ap.add_argument("--model-id", default="yolo26_native", choices=["yolo26_native", "yolo26_mnv4", "yolo26_effv2s"])
args = ap.parse_args()
p = args.portfolio
out = p / "experiments" / args.model_id / "parallel_gpu_samples.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
samples = []
with out.open("a", buffering=1) as stream:
    for _ in range(5400):
        state = json.loads((p / "run_status.json").read_text())
        activity = json.loads((p / "activity.json").read_text())
        if (p / "experiments" / args.model_id / "requested_nine_full_val.json").exists() or state.get("status") == "failed":
            break
        if activity.get("status") == "parallel_full_validation" and activity.get("model_id") == args.model_id:
            value = subprocess.check_output(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw", "--format=csv,noheader,nounits"], text=True).strip().split(",")
            sample = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "gpu_util_percent": float(value[0]),
                      "memory_used_mib": float(value[1]), "memory_total_mib": float(value[2]),
                      "power_w": float(value[3]), "pending_or_running": activity.get("pending_or_running"),
                      "completed": activity.get("completed")}
            samples.append(sample)
            stream.write(json.dumps(sample) + "\n")
            summary = {"samples": len(samples), "mean_gpu_util_percent": statistics.mean(s["gpu_util_percent"] for s in samples),
                       "peak_gpu_util_percent": max(s["gpu_util_percent"] for s in samples),
                       "fraction_samples_at_least_85_percent": sum(s["gpu_util_percent"] >= 85 for s in samples) / len(samples),
                       "peak_memory_mib": max(s["memory_used_mib"] for s in samples), "latest": sample,
                       "scope": "whole parallel validation window, includes startup and CPU COCO computation; not inference-only utilization"}
            target = out.with_name("parallel_gpu_summary.json")
            temp = target.with_suffix(".tmp")
            temp.write_text(json.dumps(summary, indent=2) + "\n")
            temp.replace(target)
        time.sleep(2)
final_path = p / "experiments" / args.model_id / "final_manifest.json"
for _ in range(1800):
    if final_path.exists():
        final = json.loads(final_path.read_text())
        proof = {"model_id": args.model_id, "performance_sha256": {
            r["validation"] + "/performance.json": hashlib.sha256((p / r["validation"] / "performance.json").read_bytes()).hexdigest()
            for r in final["models"]}}
        target = final_path.with_name("performance_artifacts_verified.json")
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(proof, indent=2) + "\n")
        temp.replace(target)
        break
    if json.loads((p / "run_status.json").read_text()).get("status") == "failed":
        break
    time.sleep(2)
