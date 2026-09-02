#!/usr/bin/env python3
"""Verify every file, metric, checkpoint load, and forward in the MIO-TCD archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))

FAMILIES = (
    "vgg19_ssd", "resnet50_ssd", "yolo26_native", "yolo26_mnv4", "yolo26_effv2s",
)
INPUT_SIZE = {"vgg19_ssd": 416, "resnet50_ssd": 416,
              "yolo26_native": 640, "yolo26_mnv4": 640, "yolo26_effv2s": 640}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_model(checkpoint: Path, row: dict, device: str):
    import torch
    model_id, level = row["model_id"], int(row["level"])
    if level > 0:
        if not model_id.endswith("_ssd"):
            from model_library.compat import register_legacy_checkpoint_modules
            register_legacy_checkpoint_modules(model_id)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if saved.get("format") != "aldpm_physical_module_v1" or saved.get("model_id") != model_id:
            raise ValueError(f"not a matching physical checkpoint: {checkpoint}")
        return saved["model"].float().to(device).eval()
    if model_id.endswith("_ssd"):
        from model_library.vision_eval.ssd import load_checkpoint
        return load_checkpoint(checkpoint, device)[0]
    from model_library.compat import register_legacy_checkpoint_modules
    register_legacy_checkpoint_modules(model_id)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = saved.get("ema")
    if model is None:
        model = saved["model"]
    return model.float().to(device).eval()


def verify(archive: Path, device: str, skip_forward: bool = False) -> dict:
    archive = archive.resolve()
    manifest = json.loads((archive / "manifest.json").read_text())
    if manifest.get("model_count") != 50 or tuple(manifest.get("families", [])) != FAMILIES:
        raise ValueError("archive must contain the five expected families and 50 models")
    declared = manifest.get("files", {})
    actual = {str(path.relative_to(archive)) for path in archive.rglob("*")
              if path.is_file() and path.name != "manifest.json"}
    if actual != set(declared):
        raise ValueError(f"archive file inventory differs: missing={set(declared)-actual}, extra={actual-set(declared)}")
    for name, proof in declared.items():
        path = archive / name
        if path.stat().st_size != int(proof["bytes"]) or sha256(path) != proof["sha256"]:
            raise ValueError(f"archive file differs from manifest: {name}")

    rows = manifest.get("models", [])
    checks = []
    for model_id in FAMILIES:
        family = sorted((row for row in rows if row["model_id"] == model_id), key=lambda row: row["level"])
        if [int(row["level"]) for row in family] != list(range(10)):
            raise ValueError(f"{model_id} does not contain exactly P00-P09")
        previous_macs = None
        for row in family:
            level = int(row["level"])
            metrics = row["metrics"]
            if metrics["images"] != 22000 or metrics["ground_truth_boxes"] != 67647:
                raise ValueError(f"{model_id} P{level:02d} validation contract differs")
            if not math.isfinite(float(metrics["AP50_95"])) or float(metrics["AP50_95"]) < 0.20:
                raise ValueError(f"{model_id} P{level:02d} quality gate failed")
            macs = int(row["macs"])
            if previous_macs is not None and macs > previous_macs:
                raise ValueError(f"{model_id} MACs are not non-increasing")
            previous_macs = macs
            checkpoint = archive / row["checkpoint"]
            if sha256(checkpoint) != row["checkpoint_sha256"]:
                raise ValueError(f"{model_id} P{level:02d} checkpoint SHA differs")
            validation = archive / "validation" / f"{model_id}__p{level:02d}"
            record = json.loads((validation / "record.json").read_text())
            observed = json.loads((validation / "metrics.json").read_text())
            if record["metrics"] != metrics or observed != metrics:
                raise ValueError(f"{model_id} P{level:02d} metric evidence differs")
            check = {"model_id": model_id, "level": level, "checkpoint_sha256": row["checkpoint_sha256"],
                     "metrics_verified": True, "forward_verified": False}
            if not skip_forward:
                import torch
                from model_library.pruning.local import RawDetector, assert_finite
                model = load_model(checkpoint, row, device)
                parameters = sum(parameter.numel() for parameter in model.parameters())
                if parameters != int(row["parameters"]):
                    raise ValueError(f"{model_id} P{level:02d} parameter count differs")
                for name, tensor in model.state_dict().items():
                    if not torch.isfinite(tensor).all():
                        raise ValueError(f"{model_id} P{level:02d} non-finite state: {name}")
                sample = torch.rand(1, 3, INPUT_SIZE[model_id], INPUT_SIZE[model_id], device=device)
                with torch.inference_mode():
                    assert_finite(RawDetector(model, model_id)(sample))
                check.update(forward_verified=True, parameters=parameters)
                del model, sample
                if device.startswith("cuda"):
                    torch.cuda.empty_cache()
            checks.append(check)
    result = {
        "status": "verified", "archive": str(archive), "files": len(declared), "models": len(checks),
        "manifest_sha256": sha256(archive / "manifest.json"),
        "full_checkpoint_forward_verification": not skip_forward,
        "p09_AP50_95": {model_id: next(row for row in rows if row["model_id"] == model_id and row["level"] == 9)["metrics"]["AP50_95"]
                         for model_id in FAMILIES},
        "checks": checks, "verified_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path,
                        default=ROOT / "model_library/miotcd_pruning_models_final_20260901")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--skip-forward", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.archive, args.device, args.skip_forward)
    text = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
