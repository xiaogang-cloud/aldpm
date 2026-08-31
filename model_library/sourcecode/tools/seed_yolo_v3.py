#!/usr/bin/env python3
"""Verify the three existing Native raw seeds before extending raw-only search."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.pruning.yolo_v3 import initialize, evaluate, sha256, write_json, now


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--portfolio", type=Path, required=True)
    p.add_argument("--old", type=Path, required=True)
    args = p.parse_args()
    records = initialize(args.portfolio, args.old)
    lock = (args.portfolio / "gpu_queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {"status": "running", "stage": "native_raw_seed_validation", "started_at": now(),
              "pid": os.getpid(), "gradient_updates": 0, "results": []}
    try:
        write_json(args.portfolio / "seed_status.json", status)
        source = json.loads((args.old / "experiments/yolo26_native/pilot_structures/status.json").read_text())
        for c in reversed(source["candidates"]):
            path = args.portfolio / "experiments/seeds" / f"native_raw_p{c['level']:02d}.pt"
            path.parent.mkdir(parents=True, exist_ok=True)
            oldpath = args.old / "experiments/yolo26_native/pilot_structures" / f"p{c['level']:02d}_raw.pt"
            assert sha256(oldpath) == c["raw_sha256"]
            if not path.exists():
                shutil.copy2(oldpath, path)
            assert sha256(path) == c["raw_sha256"]
            metadata = {"checkpoint": str(path.relative_to(args.portfolio)), "checkpoint_sha256": c["raw_sha256"],
                        "kind": "raw_unfinetuned_seed", "macs": c["macs"], "parameters": c["parameters"],
                        "operations": c["operations_from_original"], "original_sha256": c["source_sha256"]}
            write_json(path.with_suffix(".json"), metadata)
            metrics = evaluate(args.portfolio, "yolo26_native", path, c["raw_sha256"], f"yolo26_native__seed_raw_p{c['level']:02d}")
            status["results"].append(metadata | {"metrics": metrics})
            write_json(args.portfolio / "seed_status.json", status)
        status["status"] = "complete"
    except Exception:
        status.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        status["updated_at"] = now()
        write_json(args.portfolio / "seed_status.json", status)


if __name__ == "__main__":
    main()
