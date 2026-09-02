#!/usr/bin/env python3
"""Prepare one sequence-level UA-DETRAC split for every model family."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model_library.vision_data import prepare_detrac_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path, default=ROOT / "datasets" / "UA-DETRAC" / "train"
    )
    parser.add_argument(
        "--output-root", type=Path, default=ROOT / "datasets" / "UA-DETRAC" / "derived"
    )
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260828)
    args = parser.parse_args()
    summary = prepare_detrac_dataset(
        args.source_root,
        args.output_root,
        validation_fraction=args.val_fraction,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
