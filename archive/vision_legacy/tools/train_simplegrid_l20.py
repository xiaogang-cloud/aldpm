#!/usr/bin/env python3
"""Train VGG-19/ResNet-50 SimpleGrid experiments from one YAML config."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vision_data import SimpleGridManifestDataset
from vision_training import SimpleGridLoss


def resolve_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def load_detector(config: dict[str, Any]) -> torch.nn.Module:
    detector_file = resolve_path(config["model"]["detector_file"])
    spec = importlib.util.spec_from_file_location("aldpm_trained_detector", detector_file)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import detector from {detector_file}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    detector_class = getattr(module, config["model"]["class_name"])
    pretrained = bool(config["model"]["imagenet_pretrained"])
    pretrained_weights = config["model"].get("pretrained_weights")
    if pretrained and not pretrained_weights:
        raise RuntimeError("ImageNet initialization requires model.pretrained_weights")
    return detector_class(
        pretrained=pretrained,
        pretrained_weights=(resolve_path(pretrained_weights) if pretrained_weights else None),
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cosine_with_warmup(step: int, *, warmup_steps: int, total_steps: int, minimum_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return max(1, step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum_ratio + (1.0 - minimum_ratio) * cosine


def mean_validation_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    *,
    amp: bool,
    channels_last: bool,
) -> float:
    model.eval()
    total = torch.zeros((), device=device)
    batches = 0
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(images), targets)
            if not torch.isfinite(loss).all():
                raise RuntimeError("non-finite validation loss; refusing to save checkpoint")
            total += loss.detach()
            batches += 1
    return float(total / max(1, batches))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    training = config["training"]
    seed = int(training["seed"])
    seed_everything(seed)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA training requested but CUDA is unavailable")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(training["tf32"])
        torch.backends.cudnn.allow_tf32 = bool(training["tf32"])
    torch.use_deterministic_algorithms(bool(training["deterministic"]), warn_only=True)

    derived_root = resolve_path(config["dataset"]["derived_root"])
    dataset_options = {
        "image_size": int(config["input_size"][0]),
        "grid_size": int(config["detection_head"]["grid_size"]),
        "normalize_imagenet": True,
    }
    train_dataset = SimpleGridManifestDataset(
        derived_root / "manifests" / "train.jsonl",
        training=True,
        horizontal_flip_probability=float(training["augmentation"]["horizontal_flip"]),
        **dataset_options,
    )
    val_dataset = SimpleGridManifestDataset(
        derived_root / "manifests" / "val.jsonl",
        training=False,
        **dataset_options,
    )
    generator = torch.Generator().manual_seed(seed)
    loader_options = {
        "batch_size": int(training["batch_size"]),
        "num_workers": int(training["workers"]),
        "pin_memory": device.type == "cuda",
        "persistent_workers": int(training["workers"]) > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **loader_options,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, drop_last=False, **loader_options)

    model = load_detector(config).to(device)
    channels_last = bool(training["channels_last"])
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = SimpleGridLoss(
        box_weight=float(training["loss"]["box_weight"]),
        positive_objectness_weight=float(training["loss"]["positive_objectness_weight"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        betas=tuple(float(value) for value in training["betas"]),
    )
    accumulation = int(training["gradient_accumulation"])
    epochs = int(training["epochs"])
    updates_per_epoch = math.ceil(len(train_loader) / accumulation)
    total_steps = epochs * updates_per_epoch
    warmup_steps = int(training["warmup_epochs"] * updates_per_epoch)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: cosine_with_warmup(
            step,
            warmup_steps=warmup_steps,
            total_steps=total_steps,
            minimum_ratio=float(training["minimum_lr_ratio"]),
        ),
    )
    amp = bool(training["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    output_dir = resolve_path(training["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_log = output_dir / "metrics.jsonl"
    if args.resume is None and metrics_log.exists():
        raise RuntimeError(f"refusing to mix a new run with existing history: {metrics_log}")
    start_epoch = 0
    best_val_loss = float("inf")
    stale_epochs = 0
    if args.resume is not None:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_val_loss = float(checkpoint["best_val_loss"])
        stale_epochs = int(checkpoint.get("stale_epochs", 0))

    patience = int(training["early_stopping_patience"])
    minimum_improvement = float(training["early_stopping_min_delta"])
    for epoch in range(start_epoch, epochs):
        epoch_started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_train_loss = torch.zeros((), device=device)
        for batch_index, (images, targets) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            if channels_last:
                images = images.contiguous(memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                loss = criterion(model(images), targets) / accumulation
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"non-finite train loss at epoch {epoch + 1}, batch {batch_index + 1}")
            scaler.scale(loss).backward()
            should_step = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(train_loader)
            if should_step:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(training["gradient_clip_norm"]))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            total_train_loss += loss.detach() * accumulation
            if batch_index % 100 == 0:
                print(json.dumps({"event": "train_progress", "epoch": epoch + 1,
                                  "batch": batch_index + 1, "batches": len(train_loader),
                                  "elapsed_seconds": time.monotonic() - epoch_started}), flush=True)

        val_loss = mean_validation_loss(
            model,
            val_loader,
            criterion,
            device,
            amp=amp,
            channels_last=channels_last,
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": float(total_train_loss / len(train_loader)),
            "val_loss": val_loss,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.monotonic() - epoch_started,
        }
        print(json.dumps(epoch_record))
        with metrics_log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, separators=(",", ":")) + "\n")
        improved = val_loss < best_val_loss - minimum_improvement
        if improved:
            best_val_loss = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        state = {
            "model_id": config["model_id"],
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_loss": best_val_loss,
            "stale_epochs": stale_epochs,
            "config": config,
        }
        torch.save(state, output_dir / "last.pt")
        if improved:
            torch.save(state, output_dir / "best.pt")
        if (epoch + 1) % int(training["save_period"]) == 0:
            torch.save(state, output_dir / f"epoch_{epoch + 1:03d}.pt")
        if stale_epochs >= patience:
            break


if __name__ == "__main__":
    main()
