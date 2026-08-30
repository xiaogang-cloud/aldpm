"""Resolve historical YOLO pickle paths without keeping root-level vision packages.

Call before loading trusted, hash-verified historical checkpoints. No model
weights are downloaded or rewritten by this compatibility layer.
"""
import importlib
import sys


def register_legacy_checkpoint_modules(model_id):
    names = ["vision_training", "vision_training.pretrained", "vision_models"]
    if model_id == "yolo26_mnv4":
        names += ["vision_models.mnv4_registry", "vision_models.yolo26_mnv4"]
    elif model_id == "yolo26_effv2s":
        names += ["vision_models.effv2s_registry", "vision_models.yolo26_effv2s"]
    elif model_id != "yolo26_native":
        raise ValueError(f"Unsupported YOLO model identity: {model_id}")
    for name in names:
        module = importlib.import_module("model_library." + name)
        existing = sys.modules.get(name)
        if existing is not None and existing is not module:
            raise RuntimeError(f"Conflicting legacy module already loaded: {name}")
        sys.modules[name] = module
