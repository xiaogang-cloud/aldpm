#!/usr/bin/env python3
"""Evaluate a classic SSD checkpoint with the shared COCO evaluator."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from model_library.vision_eval.ssd import evaluate, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--limit", type=int, help="smoke only; omit for formal metrics")
    args = parser.parse_args()
    model, _ = load_checkpoint(args.checkpoint, args.device)
    metrics = evaluate(model, args.manifest, args.output_dir,
                       device=args.device, limit=args.limit)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
