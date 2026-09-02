from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--low-pressure", type=float, default=0.2)
    parser.add_argument("--high-pressure", type=float, default=0.8)
    parser.add_argument("--min-tv-distance", type=float, default=0.05)
    parser.add_argument("--min-deterministic-models", type=int, default=5)
    parser.add_argument("--min-deterministic-nodes", type=int, default=2)
    args = parser.parse_args()

    with args.csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise SystemExit("empty inference CSV")
    probability_keys = sorted(
        (key for key in rows[0] if key.startswith("model_prob_")),
        key=lambda key: int(key.rsplit("_", 1)[1]),
    )
    if not probability_keys:
        raise SystemExit("model probability columns are missing")

    low = [row for row in rows if float(row["pressure"]) <= args.low_pressure]
    high = [row for row in rows if float(row["pressure"]) >= args.high_pressure]
    if not low or not high:
        raise SystemExit("evaluation did not cover both low and high pressure")

    def mean_prob(group: list[dict[str, str]]) -> np.ndarray:
        return np.asarray([
            [float(row[key]) for key in probability_keys] for row in group
        ]).mean(axis=0)

    low_prob = mean_prob(low)
    high_prob = mean_prob(high)
    tv_distance = float(0.5 * np.abs(low_prob - high_prob).sum())
    deterministic_counts = Counter(int(row["model_id"]) for row in rows)
    if "node_id" not in rows[0]:
        raise SystemExit("node_id column is missing")
    deterministic_node_counts = Counter(int(row["node_id"]) for row in rows)
    deterministic_joint_counts = Counter(
        (int(row["node_id"]), int(row["model_id"])) for row in rows
    )
    low_argmax = int(low_prob.argmax())
    high_argmax = int(high_prob.argmax())
    passed = (
        len(deterministic_counts) >= args.min_deterministic_models
        and len(deterministic_node_counts) >= args.min_deterministic_nodes
        and low_argmax != high_argmax
        and tv_distance >= args.min_tv_distance
    )
    result = {
        "passed": passed,
        "rows": len(rows),
        "low_pressure_rows": len(low),
        "high_pressure_rows": len(high),
        "deterministic_model_counts": dict(sorted(deterministic_counts.items())),
        "deterministic_node_counts": dict(sorted(deterministic_node_counts.items())),
        "deterministic_joint_action_counts": {
            f"node_{node}_model_{model}": count
            for (node, model), count in sorted(deterministic_joint_counts.items())
        },
        "low_pressure_argmax": low_argmax,
        "high_pressure_argmax": high_argmax,
        "low_high_tv_distance": tv_distance,
        "low_pressure_mean_probabilities": low_prob.tolist(),
        "high_pressure_mean_probabilities": high_prob.tolist(),
    }
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
