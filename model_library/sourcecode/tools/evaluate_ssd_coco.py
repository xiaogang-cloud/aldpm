#!/usr/bin/env python3
"""Evaluate a classic SSD checkpoint with the shared COCO evaluator."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from model_library.vision_eval.ssd import evaluate, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="smoke only; omit for formal metrics")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    model, checkpoint = load_checkpoint(args.checkpoint, args.device)
    class_names = checkpoint["config"].get("dataset", {}).get("class_names", ["vehicle"])
    categories = {index + 1: name for index, name in enumerate(class_names)}
    metrics = evaluate(model, args.manifest, args.output_dir,
                       device=args.device, limit=args.limit, batch_size=args.batch_size,
                       workers=args.workers, categories=categories)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
