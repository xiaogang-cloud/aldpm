#!/usr/bin/env python3
"""Run one cache-compatible formal MIO-TCD candidate validation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from model_library.sourcecode.tools.run_miotcd_pruning import MIN_AP, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--candidate", required=True, type=int)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--val-manifest", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    status_path = args.portfolio / "families" / args.model_id / "status.json"
    state = json.loads(status_path.read_text())
    matches = [row for row in state.get("candidates", [])
               if int(row.get("candidate", -1)) == args.candidate]
    if len(matches) != 1:
        raise ValueError(f"candidate {args.candidate} is not uniquely recorded")
    row = matches[0]
    if float(row["probe"]["AP50_95"]) < MIN_AP:
        raise ValueError("refusing formal validation for a probe-rejected candidate")

    checkpoint = args.portfolio / row["checkpoint"]
    runtime_args = SimpleNamespace(
        portfolio=args.portfolio,
        scratch_root=args.scratch_root,
        model_id=args.model_id,
        val_manifest=args.val_manifest,
        workers=args.workers,
        probe_images=1024,
        resume=False,
    )
    metrics = run_evaluation(
        runtime_args,
        checkpoint,
        row["checkpoint_sha256"],
        f"{args.model_id}__c{args.candidate:02d}",
        True,
        args.batch_size,
    )
    print(json.dumps({
        "model_id": args.model_id,
        "candidate": args.candidate,
        "AP50_95": metrics["AP50_95"],
        "passed": float(metrics["AP50_95"]) >= MIN_AP,
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
