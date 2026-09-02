"""Build one ten-level PPO simulation catalog per detector family.

The generated latency is an explicitly synthetic pre-board proxy derived from
MACs.  It must be replaced by Jetson Orin Nano measurements before real-mode
training or formal evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "model_library/pruning_models_final_20260831/manifest.json"
DEFAULT_OUTPUT = ROOT / "configs/scheduler_catalogs"


def build_catalogs(manifest_path: Path, output_dir: Path) -> list[Path]:
    manifest = json.loads(manifest_path.read_text())
    groups: dict[str, list[dict]] = {}
    for row in manifest["models"]:
        groups.setdefault(str(row["model_id"]), []).append(row)
    destinations = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for model_id, rows in sorted(groups.items()):
        rows.sort(key=lambda row: int(row["level"]))
        if len(rows) != 10 or [int(row["level"]) for row in rows] != list(range(10)):
            raise ValueError(f"{model_id} must contain exactly P00-P09")
        max_macs = max(float(row["macs"]) for row in rows)
        catalog = []
        for row in rows:
            metrics = row["metrics"]
            mac_ratio = float(row["macs"]) / max_macs
            catalog.append({
                "id": int(row["level"]),
                "level": int(row["level"]),
                "model_group": model_id,
                "name": Path(row["checkpoint"]["path"]).name,
                "checkpoint_path": row["checkpoint"]["path"],
                "checkpoint_sha256": row["checkpoint"]["sha256"],
                "mAP": float(metrics["AP50_95"]),
                "AR_max100": float(metrics["AR_max100"]),
                "coco_metrics": metrics,
                "parameters": int(row["parameters"]),
                "macs_g": float(row["macs"]) / 1e9,
                "input_size": int(row["input_size"]),
                "simulation_latency_ms": 35.0 + 65.0 * mac_ratio,
                "latency_ms": None,
                "energy_per_frame_mj": None,
                "profile_device": "pending_jetson_orin_nano",
                "profile_status": "synthetic_proxy_only",
            })
        destination = output_dir / f"{model_id}.json"
        destination.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
        destinations.append(destination)
    return destinations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    for path in build_catalogs(args.manifest, args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
