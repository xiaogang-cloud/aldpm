#!/usr/bin/env python3
"""Canonical COCO evaluation for trusted physical modules, without rebuilding widths."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "model_library/runtime/cache/pruning_matplotlib"))
from model_library.tools.prepare_pruning_portfolio import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--manifest", type=Path, default=ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, help="Small smoke only, never formal metrics")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--expected-boxes", type=int)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("output directory already exists; refusing overwrite")
    if args.limit is not None and args.limit <= 0:
        parser.error("limit must be positive")
    if sha256(args.checkpoint) != args.sha256:
        parser.error("checkpoint SHA mismatch; refusing pickle load")
    if args.limit is None and (args.device == "cpu" or args.device == "mps"):
        parser.error("full canonical COCO evaluation requires the approved GPU stage")
    if (args.expected_images is None) != (args.expected_boxes is None):
        parser.error("--expected-images and --expected-boxes must be provided together")
    if args.limit is None and args.expected_images is None:
        # Preserve the historical UA-DETRAC default while allowing an explicit
        # contract for another fixed validation dataset such as MIO-TCD.
        from model_library.data_contract import manifest_summary
        from model_library.runtime import VAL_CONTRACT
        if args.manifest.name != "val.jsonl" or manifest_summary(args.manifest) != VAL_CONTRACT:
            parser.error("formal evaluation requires an explicit validation contract")
        args.expected_images = int(VAL_CONTRACT["images"])
        args.expected_boxes = int(VAL_CONTRACT["ground_truth_boxes"])
    import torch
    torch.set_num_threads(4)
    if not args.model_id.endswith("_ssd"):
        from model_library.compat import register_legacy_checkpoint_modules
        register_legacy_checkpoint_modules(args.model_id)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "aldpm_physical_module_v1" or checkpoint.get("model_id") != args.model_id:
        parser.error("not a matching physical checkpoint")
    if args.model_id.endswith("_ssd"):
        from model_library.vision_eval.ssd import evaluate
        model = checkpoint["model"].float().to(args.device).eval()
        class_names = checkpoint.get("metadata", {}).get("class_names", ["vehicle"])
        categories = {index + 1: name for index, name in enumerate(class_names)}
        metrics = evaluate(model, args.manifest, args.output_dir, device=args.device, limit=args.limit,
                           batch_size=args.batch_size, workers=args.workers, categories=categories)
        print(json.dumps(metrics, ensure_ascii=False, indent=2))
    else:
        del checkpoint
        command = [sys.executable, str(ROOT / "model_library/sourcecode/tools/evaluate_yolo_coco.py"),
                   "--checkpoint", str(args.checkpoint), "--model-id", args.model_id,
                   "--manifest", str(args.manifest), "--output-dir", str(args.output_dir),
                   "--device", args.device, "--image-size", "640",
                   "--batch-size", str(args.batch_size), "--workers", str(args.workers)]
        if args.limit is not None:
            command += ["--limit", str(args.limit)]
        subprocess.run(command, check=True)
    if args.limit is None:
        result = json.loads((args.output_dir / "metrics.json").read_text())
        if (result["images"] != args.expected_images or
                result["ground_truth_boxes"] != args.expected_boxes):
            raise ValueError("Incomplete canonical COCO evaluation; refusing formal completion marker")
    (args.output_dir / "physical_candidate_evaluation.json").write_text(json.dumps({
        "checkpoint_sha256": args.sha256, "manifest_sha256": sha256(args.manifest),
        "model_id": args.model_id, "limit": args.limit, "formal": args.limit is None,
        "device": args.device, "checkpoint": str(args.checkpoint),
        "batch_size": args.batch_size, "workers": args.workers,
        "expected_images": args.expected_images, "expected_boxes": args.expected_boxes,
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
