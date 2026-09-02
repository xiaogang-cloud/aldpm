#!/usr/bin/env python3
"""Sequential GPU-only canonical validation of the explicit selected inventory.

Run only after the GPU server is available. Keeps checkpoint structures intact,
hash-checks every input, and stops on failure. Does not train or build TensorRT.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import platform
import fcntl
from datetime import datetime
from threading import Lock
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.tools.prepare_pruning_portfolio import DEFAULT_OUTPUT, MODEL_DIRS, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--model-id", help="Optional single-family validation")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--prepare-only", action="store_true", help="Verify/adopt complete artifacts without launching new models")
    parser.add_argument("--resume", action="store_true", help="Verify and retain completed evidence")
    parser.add_argument("--batch-policy", type=Path, help="Validated per-family batch/workers JSON")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.output_root.exists() and not args.resume:
        parser.error("use a new output directory; existing evaluation evidence is immutable")
    if not args.device.startswith("cuda:"):
        parser.error("use an explicit NVIDIA GPU such as cuda:0")
    if args.batch_size < 1 or args.workers < 0:
        parser.error("invalid batch size or workers")
    policy = {}
    if args.batch_policy:
        calibration = json.loads(args.batch_policy.read_text())
        if calibration.get("status") != "passed":
            parser.error("batch policy has not passed numerical calibration")
        policy = calibration["policy"]
    import torch
    if not torch.cuda.is_available():
        parser.error("NVIDIA CUDA unavailable; this is not a local CPU smoke entry")
    from model_library.data_contract import manifest_summary
    from model_library.runtime import VAL_CONTRACT
    manifest = ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl"
    if manifest_summary(manifest) != VAL_CONTRACT:
        parser.error("canonical validation split fingerprint changed")
    inventory = json.loads((args.portfolio / "candidate_inventory.json").read_text())
    if args.model_id is None and (inventory["original_count"] != 5 or inventory["pruned_count"] != 45):
        parser.error("inventory must contain exactly five originals and 45 verified structural candidates")
    selected = [m for m in inventory["models"] if args.model_id is None or m["model_id"] == args.model_id]
    if not selected:
        parser.error("no matching candidates")
    if args.model_id is not None and sorted(m["level"] for m in selected) != list(range(10)):
        parser.error("selected family must contain its original and all nine checked levels")
    folders = {json.loads((ROOT / "model_library/runtime/models" / folder / "manifest.json").read_text())["model_id"]: folder
               for folder in MODEL_DIRS}
    args.output_root.mkdir(parents=True, exist_ok=args.resume)
    lock_handle = (args.output_root / ".runner.lock").open("a")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("another runner owns this output directory")
    status = {"scope": "canonical COCO validation only", "status": "running", "device": args.device,
              "gpu": torch.cuda.get_device_name(torch.device(args.device)), "torch": torch.__version__,
              "python": platform.python_version(), "cuda_runtime": torch.version.cuda,
              "packages": {name: version(name) for name in
                           ("torchvision", "ultralytics", "timm", "pycocotools", "torch-pruning")},
              "precision": "FP32 (no AMP or TensorRT)", "batch_size": args.batch_size,
              "inventory_sha256": sha256(args.portfolio / "candidate_inventory.json"),
              "validation_contract": VAL_CONTRACT, "results": []}
    if args.resume:
        status = json.loads((args.output_root / "status.json").read_text())
        if status["validation_contract"] != VAL_CONTRACT or status["inventory_sha256"] != sha256(args.portfolio / "candidate_inventory.json"):
            parser.error("resume inputs differ from original run")
        if status["torch"] != torch.__version__:
            parser.error("resume PyTorch version changed")
        known = {(c["model_id"], c["level"]): c for c in selected}
        seen = set()
        for row in status["results"]:
            key = (row["model_id"], row["level"])
            if key in seen or key not in known or row["checkpoint_sha256"] != known[key]["checkpoint_sha256"]:
                parser.error("invalid/duplicate checkpoint in resume evidence")
            seen.add(key)
            output = args.output_root / f"{key[0]}__p{key[1]:02d}"
            files = ("metrics.json", "ground_truth.coco.json", "detections.coco.json")
            metrics = json.loads((output / "metrics.json").read_text())
            if any(metrics[k] != VAL_CONTRACT[k] for k in ("images", "ground_truth_boxes")):
                parser.error("cannot resume an incomplete candidate; preserve it in a separate run")
            hashes = {f: sha256(output / f) for f in files}
            if row["status"] == "complete":
                if hashes != row["evidence"] or metrics != row["metrics"]:
                    parser.error("completed evidence changed")
            elif row["status"] == "running":
                if key[1] > 0:
                    marker = json.loads((output / "physical_candidate_evaluation.json").read_text())
                    if not marker["formal"] or marker["checkpoint_sha256"] != row["checkpoint_sha256"]:
                        parser.error("missing full validation completion marker")
                finished = datetime.fromtimestamp((output / "metrics.json").stat().st_mtime).astimezone()
                row.update(status="complete", metrics=metrics, evidence=hashes, exit_code=None,
                           finished_at=finished.isoformat(),
                           wall_seconds=finished.timestamp()-datetime.fromisoformat(row["started_at"]).timestamp(),
                           recovery="adopted complete hash-checked evidence after controlled batch handover; old child exited")
            else:
                parser.error("cannot silently resume a failed candidate")
            row.setdefault("batch_size", 1)
            row.setdefault("workers", 0)
        status["status"] = "running"
        status.pop("error", None)
    status["batch_size"] = "per-candidate; see each row"
    status.setdefault("execution_changes", []).append(dict(
        at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), batch_policy=policy,
        policy_sha256=sha256(args.batch_policy) if args.batch_policy else None,
        default_batch_size=args.batch_size, default_workers=args.workers, resume=args.resume, concurrent_jobs=args.jobs))

    save_lock = Lock()

    def save():
        with save_lock:
            save_unlocked()

    def save_unlocked():
        temporary = args.output_root / "status.tmp"
        temporary.write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(args.output_root / "status.json")

    save()
    if args.prepare_only:
        status["status"] = "waiting_for_batch_control"
        save()
        return
    def validate_candidate(candidate):
        model_id, level = candidate["model_id"], candidate["level"]
        path = args.portfolio / candidate["checkpoint"]
        if sha256(path) != candidate["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed: {path}")
        if any(r["model_id"] == model_id and r["level"] == level and r["status"] == "complete" for r in status["results"]):
            return
        config = policy.get(model_id, {})
        batch_size = config.get("batch_size", args.batch_size)
        workers = config.get("workers", args.workers)
        strict_fp32 = config.get("allow_tf32") is False
        name = f"{model_id}__p{level:02d}"
        output = args.output_root / name
        if level == 0:
            script = ROOT / "model_library/sourcecode" / folders[model_id] / "validate.py"
            command = [sys.executable, str(script), "--checkpoint", str(path), "--manifest", str(manifest),
                       "--output-dir", str(output), "--device", args.device]
        else:
            command = [sys.executable, str(ROOT / "model_library/sourcecode/tools/evaluate_pruned_candidate.py"),
                       "--checkpoint", str(path), "--sha256", candidate["checkpoint_sha256"],
                       "--model-id", model_id, "--manifest", str(manifest),
                       "--output-dir", str(output), "--device", args.device]
        command += ["--batch-size", str(batch_size), "--workers", str(workers)]
        row = {"model_id": model_id, "level": level, "command": command,
               "batch_size": batch_size, "workers": workers, "concurrent_jobs": args.jobs,
               "allow_tf32": not strict_fp32,
               "checkpoint_sha256": candidate["checkpoint_sha256"], "status": "running",
               "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        status["results"].append(row)
        save()
        print(f"Validating {name}", flush=True)
        started = time.monotonic()
        with (args.output_root / (name + ".log")).open("x") as log:
            result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "YOLO_OFFLINE": "1", "PYTHONUNBUFFERED": "1",
                                         "ALDPM_STRICT_FP32": "1" if strict_fp32 else "0",
                                         "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"})
        row["exit_code"] = result.returncode
        row["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        row["wall_seconds"] = time.monotonic() - started
        if result.returncode:
            row["status"] = "failed"
            raise RuntimeError(f"Validation failed for {name}; see its log")
        metrics = json.loads((output / "metrics.json").read_text())
        if any(metrics[key] != VAL_CONTRACT[key] for key in ("images", "ground_truth_boxes")):
            raise ValueError(f"Incomplete validation: {name}")
        row.update(status="complete", metrics=metrics,
                   evidence={f: sha256(output / f) for f in
                             ("metrics.json", "ground_truth.coco.json", "detections.coco.json")})
        save()
    try:
        # Bounded submission: on an error, finish the other active job but launch no new work.
        pending = iter(selected)
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            active = set()
            for _ in range(args.jobs):
                candidate = next(pending, None)
                if candidate is not None:
                    active.add(executor.submit(validate_candidate, candidate))
            while active:
                finished, active = wait(active, return_when=FIRST_COMPLETED)
                for future in finished:
                    future.result()
                for _ in finished:
                    candidate = next(pending, None)
                    if candidate is not None:
                        active.add(executor.submit(validate_candidate, candidate))
        status["status"] = "complete"
    except BaseException as exc:
        status.update(status="failed_or_interrupted", error=str(exc))
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
