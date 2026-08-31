#!/usr/bin/env python3
"""CPU forward-check the nine downloaded physical candidates at the real input size."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import torch
from model_library.compat import register_legacy_checkpoint_modules
from model_library.pruning.local import assert_finite
from model_library.pruning.yolo_v3 import sha256, fingerprint, write_json

ap = argparse.ArgumentParser()
ap.add_argument("--portfolio", type=Path, required=True)
args = ap.parse_args()
p = args.portfolio
run = p / "experiments/yolo26_native"
plan = json.loads((run / "selection_plan.json").read_text())
sync = json.loads((p / "local_sync_status.json").read_text())
result_path = run / "local_forward_verified.json"
report = json.loads(result_path.read_text()) if result_path.exists() else {"models": {}}
torch.set_num_threads(4)
register_legacy_checkpoint_modules("yolo26_native")
for name in plan["selected_candidates"]:
    meta = run / "candidates" / (name + ".json")
    if not meta.exists():
        continue
    row = json.loads(meta.read_text())
    if sync.get("hashes", {}).get(row["checkpoint"]) != row["checkpoint_sha256"]:
        continue
    checkpoint = p / row["checkpoint"]
    assert sha256(checkpoint) == row["checkpoint_sha256"]
    if report["models"].get(name, {}).get("checkpoint_sha256") == row["checkpoint_sha256"]:
        continue
    start = time.monotonic()
    network = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"].float().eval()
    assert fingerprint(network) == row["state_fingerprint"]
    with torch.inference_mode():
        assert_finite(network(torch.zeros(1, 3, 640, 640)))
    assert fingerprint(network) == row["state_fingerprint"]
    report["models"][name] = {"checkpoint_sha256": row["checkpoint_sha256"], "status": "passed",
                              "device": "cpu", "input_shape": [1, 3, 640, 640],
                              "finite_decoded_forward": True, "parameters_and_buffers_unchanged": True,
                              "seconds": time.monotonic() - start, "scope": "forward integrity only; not COCO accuracy or deployment latency"}
    del network
    report["status"] = "complete" if len(report["models"]) == 9 else "pending_downloads_or_checks"
    write_json(result_path, report)
    print(name, "passed", flush=True)
print("local_forward_count", len(report["models"]), "/9")
