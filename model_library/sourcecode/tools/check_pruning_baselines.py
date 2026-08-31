#!/usr/bin/env python3
"""Hash-check and load independent baseline copies; CPU checks are smoke only."""
from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "model_library/runtime/cache/pruning_matplotlib"))

from model_library.tools.prepare_pruning_portfolio import DEFAULT_OUTPUT, sha256


def tensor_summary(value):
    import torch
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite forward output")
        return {"shape": list(value.shape), "dtype": str(value.dtype)}
    if isinstance(value, dict):
        return {str(k): tensor_summary(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [tensor_summary(v) for v in value]
    return str(type(value).__name__)


def load_original(portfolio: Path, record: dict, device: str):
    import torch
    path = portfolio / record["copy"]
    if sha256(path) != record["checkpoint_sha256"]:
        raise ValueError(f"Untrusted or changed checkpoint: {path}")
    model_id = record["model_id"]
    if model_id.endswith("_ssd"):
        from model_library.vision_eval.ssd import load_checkpoint
        model, _ = load_checkpoint(path, device)
        return model
    from model_library.compat import register_legacy_checkpoint_modules
    register_legacy_checkpoint_modules(model_id)
    # Legacy checkpoints contain Python modules, so only load after SHA checking.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = checkpoint.get("ema")
    if model is None:
        model = checkpoint["model"]
    return model.float().to(device).eval()


def check_one(portfolio: Path, record: dict, device: str) -> dict:
    import torch
    start = time.monotonic()
    model = load_original(portfolio, record, device)
    result = {"model_id": record["model_id"], "checkpoint_sha256": record["checkpoint_sha256"],
              "device": device, "status": "checking", "input_size": record["input_size"]}
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f"Non-finite state: {name}")
    result["parameters"] = sum(p.numel() for p in model.parameters())
    size = record["input_size"]
    torch.manual_seed(42)
    sample = torch.rand(1, 3, size, size, device=device)
    with torch.inference_mode():
        if record["model_id"].endswith("_ssd"):
            features = model.detector.backbone(sample)
            result["feature_shapes"] = tensor_summary(features)
            result["raw_output"] = tensor_summary(model.detector.head(list(features.values())))
            result["inference_output"] = tensor_summary(model([sample[0]]))
        else:
            result["inference_output"] = tensor_summary(model(sample))
    result.update(status="loaded_forward_smoke_passed", elapsed_seconds=time.monotonic() - start,
                  formal_validation=False, tensorrt_validated=False)
    del model, sample
    gc.collect()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model-id")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists; use a new run filename")
    import torch
    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "timm", "torch-pruning", "onnx", "onnxruntime"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report = {"python": sys.version, "platform": platform.platform(), "packages": packages,
              "cuda_available": torch.cuda.is_available(), "mps_available": torch.backends.mps.is_available(),
              "checks": []}
    records = json.loads((args.portfolio / "originals_manifest.json").read_text())["models"]
    if args.model_id:
        records = [r for r in records if r["model_id"] == args.model_id]
        if not records:
            parser.error("unknown model ID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for record in records:
        print(f"Checking {record['model_id']}", flush=True)
        try:
            result = check_one(args.portfolio, record, args.device)
        except Exception:
            result = {"model_id": record["model_id"], "status": "failed", "error": traceback.format_exc()}
        report["checks"].append(result)
        print(json.dumps(result, ensure_ascii=False), flush=True)
        temporary = args.output.with_suffix(".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(args.output)
    return int(any(c["status"] == "failed" for c in report["checks"]))


if __name__ == "__main__":
    raise SystemExit(main())
