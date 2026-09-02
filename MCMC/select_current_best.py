from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Select the highest-AP physical compressed checkpoint already verified")
    parser.add_argument(
        "--manifest", type=Path,
        default=Path("model_library/pruning_models_final_20260831/manifest.json"),
    )
    parser.add_argument("--output", type=Path, default=Path("MCMC/outputs/current_best_selection.json"))
    args = parser.parse_args()
    document = json.loads(args.manifest.read_text())
    rows = [row for row in document["models"] if int(row["level"]) > 0 and row["validation_status"] == "complete"]
    if not rows:
        raise ValueError("manifest has no completely validated compressed checkpoint")
    best = max(rows, key=lambda row: (float(row["metrics"]["AP50_95"]), -int(row["macs"])))
    manifest_root = args.manifest.parent
    checkpoint = (manifest_root / best["checkpoint"]["path"]).resolve()
    result = {
        "selection_rule": "highest AP50_95 among physically compressed, complete-validation candidates",
        "role": "bootstrap current-best direct-run model; not a newly searched MCMC result",
        "model_id": best["model_id"],
        "level": best["level"],
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": best["checkpoint"]["sha256"],
        "map_50_95": best["metrics"]["AP50_95"],
        "macs_g": best["macs"] / 1e9,
        "flops_g": 2 * best["macs"] / 1e9,
        "parameters_m": best["parameters"] / 1e6,
        "input_size": best["input_size"],
        "canonical_metrics_json": str(
            (manifest_root / "validation" / f"{best['model_id']}__p{int(best['level']):02d}" / "metrics.json").resolve()
        ),
    }
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
