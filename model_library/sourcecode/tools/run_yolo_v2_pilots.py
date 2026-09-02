#!/usr/bin/env python3
"""Serial 5090 pilot queue: physical prune, train smoke, 3 epochs, canonical COCO."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.pruning.yolo_v2 import write_json
from model_library.tools.prepare_pruning_portfolio import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portfolio", type=Path, required=True)
    p.add_argument("--capacity", type=Path, required=True)
    p.add_argument("--resume-after-failure", action="store_true")
    args = p.parse_args()
    out = args.portfolio
    lock = (out / "pilot_queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = out / "pilot_queue_status.json"
    state = {"status": "running", "scope": "three families x three pilots; other six levels pending pilot review",
             "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "pid": os.getpid(), "steps": []}
    if previous.exists():
        if not args.resume_after_failure:
            raise FileExistsError("Existing queue state: inspect and explicitly resume, do not overwrite")
        state = json.loads(previous.read_text())
        if state["status"] != "failed":
            raise ValueError("Only a inspected failed queue may resume")
        state.update(status="running", pid=os.getpid(), resumed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    batches = {"yolo26_native": 16, "yolo26_mnv4": 16, "yolo26_effv2s": 8}
    def run(name, script, params):
        command = [sys.executable, str(ROOT / "model_library/sourcecode/tools" / script), *map(str, params)]
        earlier = [row for row in state["steps"] if row["name"] == name]
        if earlier and earlier[-1]["status"] == "complete":
            if earlier[-1]["command"] != command:
                raise ValueError("Completed step command changed: " + name)
            print("REUSE completed " + name, flush=True)
            return
        suffix = f".attempt{len(earlier) + 1}" if earlier else ""
        log = out / "experiments" / (name + suffix + ".log")
        row = {"name": name, "command": command, "status": "running", "log": str(log),
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        state["steps"].append(row)
        state["current"] = name
        write_json(out / "pilot_queue_status.json", state)
        print("START " + name, flush=True)
        with log.open("w") as stream:
            process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                       env=os.environ | {"PYTHONUNBUFFERED": "1", "ALDPM_STRICT_FP32": "1"})
            row["pid"] = process.pid
            write_json(out / "pilot_queue_status.json", state)
            code = process.wait()
        row.update(status="complete" if code == 0 else "failed", returncode=code,
                   finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
        write_json(out / "pilot_queue_status.json", state)
        if code:
            raise RuntimeError(f"{name} failed, see {log}")
    try:
        for model_id, batch in batches.items():
            run(model_id + "_generate", "prepare_yolo_v2_pilots.py", ["--portfolio", out,
                "--model-id", model_id, "--capacity", args.capacity])
            base = out / "experiments" / model_id
            report = json.loads((base / "pilot_structures/status.json").read_text())
            candidate = report["candidates"][0]
            run(model_id + "_train_smoke", "finetune_physical_yolo.py", [
                "--checkpoint", candidate["bn_checkpoint"], "--sha256", candidate["bn_sha256"],
                "--model-id", model_id, "--data", out / "manifests/smoke.yaml",
                "--output", base / "train_smoke", "--batch-size", batch,
                "--epochs", "1", "--expected-images", "256", "--workers", "4"])
            smoke = json.loads((base / "train_smoke/completed.json").read_text())
            if smoke["peak_memory_reserved_bytes"] > 30 * 1024 ** 3:
                raise RuntimeError("Smoke leaves insufficient VRAM safety margin; inspect before formal launch")
            for candidate in report["candidates"]:
                tag = f"{model_id}__p{candidate['level']:02d}"
                training = base / f"p{candidate['level']:02d}_finetune"
                run(tag + "_finetune", "finetune_physical_yolo.py", [
                    "--checkpoint", candidate["bn_checkpoint"], "--sha256", candidate["bn_sha256"],
                    "--model-id", model_id, "--data", out / "manifests/finetune.yaml",
                    "--output", training, "--batch-size", batch, "--epochs", "3"])
                trained = json.loads((training / "completed.json").read_text())
                run(tag + "_train_probe", "evaluate_yolo_coco.py", [
                    "--checkpoint", training / "finetuned.pt", "--model-id", model_id,
                    "--manifest", out / "manifests/probe.jsonl", "--output-dir", training / "train_probe",
                    "--device", "0", "--batch-size", "16", "--workers", "4"])
                metrics = json.loads((training / "train_probe/metrics.json").read_text())
                if metrics["AP50_95"] < report["baseline_probe"]["AP50_95"] * .2:
                    raise ValueError("Finetuned pilot collapsed; stop before deeper recovery")
                run(tag + "_canonical_val", "evaluate_pruned_candidate.py", [
                    "--checkpoint", training / "finetuned.pt", "--sha256", trained["checkpoint_sha256"],
                    "--model-id", model_id, "--manifest", ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl",
                    "--output-dir", out / "validation" / tag, "--device", "cuda:0",
                    "--batch-size", "32" if model_id == "yolo26_native" else "16", "--workers", "4"])
                validation = out / "validation" / tag
                write_json(validation / "verified_artifacts.json", {
                    "files": {name: sha256(validation / name) for name in
                              ("metrics.json", "ground_truth.coco.json", "detections.coco.json")},
                    "checkpoint_sha256": trained["checkpoint_sha256"], "model_id": model_id,
                    "level": candidate["level"], "training_epochs": 3})
        state["status"] = "pilots_complete_pending_grid_selection"
    except Exception:
        state["status"] = "failed"
        state["error"] = traceback.format_exc()
        raise
    finally:
        state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(out / "pilot_queue_status.json", state)


if __name__ == "__main__":
    main()
