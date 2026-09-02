#!/usr/bin/env python3
"""Train any of the three YOLO26-family experiments from its YAML record."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def build_model(config: dict[str, Any]):
    model_id = config["model_id"]
    training = config["training"]
    if model_id == "yolo26_native":
        from model_library.vision_models.yolo26_native import build_model as factory

        return factory(pretrained_checkpoint=resolve_path(training["pretrained_checkpoint"]))
    if model_id == "yolo26_mnv4":
        from model_library.vision_models.yolo26_mnv4 import build_model as factory

        return factory(pretrained_backbone_path=resolve_path(training["pretrained_backbone_path"]))
    if model_id == "yolo26_effv2s":
        from model_library.vision_models.yolo26_effv2s import build_model as factory

        return factory(pretrained_backbone_path=resolve_path(training["pretrained_backbone_path"]))
    raise ValueError(f"unsupported YOLO experiment: {model_id}")


def register_custom_modules(model_id: str) -> None:
    from model_library.compat import register_legacy_checkpoint_modules
    register_legacy_checkpoint_modules(model_id)
    if model_id == "yolo26_mnv4":
        import model_library.vision_models.yolo26_mnv4  # noqa: F401
    elif model_id == "yolo26_effv2s":
        import model_library.vision_models.yolo26_effv2s  # noqa: F401


def configure_custom_ddp_bootstrap(config: dict[str, Any]) -> None:
    """Teach Ultralytics-generated DDP workers about project-local model registries."""
    model_id = config["model_id"]
    training = config["training"]
    if model_id == "yolo26_mnv4":
        registry_module = "mnv4_registry"
    elif model_id == "yolo26_effv2s":
        registry_module = "effv2s_registry"
    else:
        return

    pretrained_path = resolve_path(training["pretrained_backbone_path"]).resolve()
    bootstrap = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT.resolve())!r})\n"
        f"from model_library.vision_models import {registry_module}\n"
        f"{registry_module}.set_offline_pretrained_path(Path({str(pretrained_path)!r}))\n"
    )

    import ultralytics.utils.dist as ultralytics_dist

    original_generate_ddp_file = ultralytics_dist.generate_ddp_file

    def generate_ddp_file_with_registry(trainer):
        generated = Path(original_generate_ddp_file(trainer))
        content = generated.read_text(encoding="utf-8")
        marker = 'if __name__ == "__main__":'
        if marker not in content:
            raise RuntimeError(f"unexpected Ultralytics DDP bootstrap format: {generated}")
        generated.write_text(
            content.replace(marker, f"{bootstrap}\n{marker}", 1),
            encoding="utf-8",
        )
        return str(generated)

    ultralytics_dist.generate_ddp_file = generate_ddp_file_with_registry


def configure_custom_local_registry(config: dict[str, Any]) -> None:
    """Keep offline custom-backbone weights available while Ultralytics rebuilds for dataset nc."""
    model_id = config["model_id"]
    training = config["training"]
    if model_id == "yolo26_mnv4":
        from model_library.vision_models import mnv4_registry as registry
    elif model_id == "yolo26_effv2s":
        from model_library.vision_models import effv2s_registry as registry
    else:
        return
    registry.set_offline_pretrained_path(
        resolve_path(training["pretrained_backbone_path"]).resolve()
    )


def configure_offline_amp_check(config: dict[str, Any]) -> None:
    """Keep Ultralytics' AMP enabled without its auxiliary public-weight download."""
    if not bool(config["training"]["amp"]):
        return
    import ultralytics.engine.trainer as ultralytics_trainer

    ultralytics_trainer.check_amp = lambda _model: True


def configure_resume_training_overrides(config: dict[str, Any]) -> None:
    """Apply approved precision and nominal-batch changes while preserving resume state."""
    import ultralytics.engine.trainer as ultralytics_trainer

    original_check_resume = ultralytics_trainer.BaseTrainer.check_resume
    original_load_checkpoint_state = ultralytics_trainer.BaseTrainer._load_checkpoint_state
    training = config["training"]

    def check_resume_with_training_overrides(trainer, overrides):
        original_check_resume(trainer, overrides)
        if trainer.resume:
            trainer.args.amp = bool(training["amp"])
            trainer.args.nbs = int(training["nominal_batch_size"])

    def load_checkpoint_state_with_amp_transition(trainer, checkpoint):
        if trainer.args.amp and not checkpoint.get("scaler"):
            checkpoint = dict(checkpoint)
            checkpoint["scaler"] = None
        return original_load_checkpoint_state(trainer, checkpoint)

    ultralytics_trainer.BaseTrainer.check_resume = check_resume_with_training_overrides
    ultralytics_trainer.BaseTrainer._load_checkpoint_state = load_checkpoint_state_with_amp_transition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    config: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training = config["training"]
    torch.backends.cuda.matmul.allow_tf32 = bool(training["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(training["tf32"])
    data_yaml = resolve_path(config["dataset"]["data_yaml"])
    if not data_yaml.is_file():
        raise FileNotFoundError(f"prepare the shared dataset first; missing {data_yaml}")
    if args.resume is None:
        model = build_model(config)
    else:
        register_custom_modules(config["model_id"])
        model = YOLO(str(args.resume), task="detect")
    configure_custom_ddp_bootstrap(config)
    configure_custom_local_registry(config)
    configure_offline_amp_check(config)
    configure_resume_training_overrides(config)
    model.train(
        data=str(data_yaml),
        epochs=int(training["epochs"]),
        patience=int(training["early_stopping_patience"]),
        batch=int(training["batch_size"]),
        imgsz=int(config["input_size"][0]),
        device=args.device,
        workers=int(training["workers"]),
        optimizer=str(training["optimizer"]),
        lr0=float(training["learning_rate"]),
        lrf=float(training["minimum_lr_ratio"]),
        momentum=float(training["momentum"]),
        weight_decay=float(training["weight_decay"]),
        warmup_epochs=float(training["warmup_epochs"]),
        cos_lr=bool(training["cosine_scheduler"]),
        amp=bool(training["amp"]),
        nbs=int(training["nominal_batch_size"]),
        seed=int(training["seed"]),
        deterministic=bool(training["deterministic"]),
        cache=bool(training["cache_images"]),
        rect=False,
        multi_scale=False,
        single_cls=bool(config["dataset"].get("single_class", True)),
        close_mosaic=int(training["augmentation"]["close_mosaic_epochs"]),
        mosaic=float(training["augmentation"]["mosaic"]),
        mixup=float(training["augmentation"]["mixup"]),
        fliplr=float(training["augmentation"]["horizontal_flip"]),
        hsv_h=float(training["augmentation"]["hsv_h"]),
        hsv_s=float(training["augmentation"]["hsv_s"]),
        hsv_v=float(training["augmentation"]["hsv_v"]),
        degrees=float(training["augmentation"]["degrees"]),
        translate=float(training["augmentation"]["translate"]),
        scale=float(training["augmentation"]["scale"]),
        shear=float(training["augmentation"]["shear"]),
        perspective=float(training["augmentation"]["perspective"]),
        project=str(resolve_path(training["output_root"])),
        name=config["model_id"],
        save_period=int(training["save_period"]),
        val=True,
        plots=True,
        resume=args.resume is not None,
    )


if __name__ == "__main__":
    main()
