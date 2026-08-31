#!/usr/bin/env python3
"""Train either classic SSD baseline without touching historical SimpleGrid runs."""
import argparse
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torchvision
import yaml
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from model_library.vision_data.ssd_manifest import SSDManifestDataset, detection_collate
from model_library.vision_models.classic_ssd import ARCHITECTURE_REVISION, build_from_config


def resolve(value):
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def provenance(config):
    derived = resolve(config["dataset"]["derived_root"])
    files = [derived / "manifests" / f"{split}.jsonl" for split in ("train", "val")]
    files += [ROOT / name for name in (
        "model_library/sourcecode/vision_models/classic_ssd.py", "model_library/sourcecode/vision_data/ssd_manifest.py",
        "model_library/sourcecode/vision_data/detrac_csv.py", "model_library/sourcecode/vision_training/pretrained.py", "model_library/sourcecode/tools/train_ssd.py",
    )]
    if config["model"]["imagenet_pretrained"]:
        files.append(resolve(config["model"]["pretrained_weights"]))
    return {
        "files": {str(path): sha256(path) for path in files},
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
    }


def lr_factor(step, warmup, total, minimum):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return minimum + (1 - minimum) * (1 + math.cos(math.pi * progress)) / 2


def on_device(images, targets, device):
    return ([image.to(device, non_blocking=True) for image in images],
            [{key: value.to(device, non_blocking=True) for key, value in target.items()}
             for target in targets])


def validate(model, loader, device):
    model.eval()
    sums = {"classification": 0.0, "bbox_regression": 0.0}
    count = 0
    with torch.inference_mode():
        for images, targets in loader:
            images, targets = on_device(images, targets, device)
            losses = model.loss_dict(images, targets)
            if not all(torch.isfinite(loss).all() for loss in losses.values()):
                raise RuntimeError("non-finite validation loss")
            for key in sums:
                sums[key] += float(losses[key]) * len(images)
            count += len(images)
    if count == 0:
        raise ValueError("empty validation loader")
    return {key: value / count for key, value in sums.items()}


def check_resume(checkpoint, config, inputs):
    if (checkpoint.get("architecture_revision") != ARCHITECTURE_REVISION
            or checkpoint.get("model_id") != config["model_id"]):
        raise ValueError("incompatible SSD checkpoint; do not resume SimpleGrid weights")
    if checkpoint.get("config") != config or checkpoint.get("provenance") != inputs:
        raise ValueError("resume requires unchanged config, manifests, weights, code and framework")


def atomic_save(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def optimizer_update(model, optimizer, scheduler, scaler, max_norm):
    """One accumulation-group boundary; overflow never updates weights or LR."""
    scale_before = scaler.get_scale()
    scaler.unscale_(optimizer)
    parameters = [p for p in model.parameters() if p.grad is not None]
    if not parameters:
        raise RuntimeError("no gradients at optimizer update")
    finite = bool(torch.stack([torch.isfinite(p.grad).all() for p in parameters]).all())
    grad_norm = None
    if finite:
        # Keep strict checking: finite elements can still overflow a norm reduction.
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            parameters, max_norm, error_if_nonfinite=True))
    elif not scaler.is_enabled():
        raise RuntimeError("non-finite gradients with AMP disabled")
    # unscale_ recorded inf/NaN. GradScaler skips optimizer.step on overflow.
    # Do not clip bad gradients or replace them with nan_to_num.
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    if finite:
        scheduler.step()
    return dict(updated=finite, grad_norm=grad_norm,
                scale_before=scale_before, scale_after=scaler.get_scale())


def parameter_probes(model):
    """Capture actual trainable weights, not BN running statistics."""
    probes = {}
    for label, module in [('backbone', model.detector.backbone), ('head', model.detector.head)]:
        probes[label] = next(module.parameters()).detach().cpu().clone()
    return probes


def parameter_probe_deltas(model, before):
    after = parameter_probes(model)
    return {f'{key}_probe_l2_delta': float(torch.linalg.vector_norm(
                after[key].double() - before[key].double())) for key in before}


def learning_probe_loss(model, samples, device):
    """Same unaugmented TRAIN images before/after; never mutate validation BN."""
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            images, targets = on_device(*detection_collate(samples), device)
            loss = sum(model.loss_dict(images, targets).values())
            if not torch.isfinite(loss):
                raise RuntimeError('non-finite fixed training-probe loss')
            return float(loss)
    finally:
        model.train(was_training)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--limit", type=int, help="smoke only: cap each split, stored in config")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.limit is not None:
        if args.limit <= 0:
            parser.error("--limit must be positive")
        config["smoke_limit"] = args.limit
    training = config["training"]
    for key in ("epochs", "batch_size", "gradient_accumulation", "save_period"):
        if int(training[key]) <= 0:
            raise ValueError(f"{key} must be positive")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    seed = int(training["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(bool(training["deterministic"]), warn_only=True)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = bool(training["tf32"])
        torch.backends.cudnn.allow_tf32 = bool(training["tf32"])

    inputs = provenance(config)
    checkpoint = None
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        check_resume(checkpoint, config, inputs)
    output = resolve(training["output_dir"])
    if not args.resume and output.exists() and any(output.iterdir()):
        raise RuntimeError(f"refusing to overwrite an existing run: {output}")
    output.mkdir(parents=True, exist_ok=True)
    log = output / "metrics.jsonl"
    if checkpoint and log.exists():
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if rows and rows[-1]["epoch"] != checkpoint["epoch"] + 1:
            raise ValueError("log/checkpoint epochs differ; restore matching history before resuming")

    derived = resolve(config["dataset"]["derived_root"])
    datasets = [SSDManifestDataset(
        derived / "manifests" / f"{split}.jsonl", training=split == "train",
        horizontal_flip_probability=float(training["augmentation"]["horizontal_flip"]),
    ) for split in ("train", "val")]
    if args.limit:
        datasets = [Subset(data, range(min(args.limit, len(data)))) for data in datasets]
    generator = torch.Generator().manual_seed(seed)
    options = dict(batch_size=int(training["batch_size"]),
                   num_workers=int(training["workers"]),
                   pin_memory=device.type == "cuda", collate_fn=detection_collate)
    # New workers each epoch + saved generator make epoch-boundary resume reproducible.
    train_loader = DataLoader(datasets[0], shuffle=True, generator=generator, **options)
    val_loader = DataLoader(datasets[1], shuffle=False, **options)
    model = build_from_config(config, initialize_backbone=checkpoint is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training["learning_rate"]),
                                 weight_decay=float(training["weight_decay"]),
                                 betas=tuple(training["betas"]))
    epochs = int(training["epochs"])
    accumulation = int(training["gradient_accumulation"])
    updates = math.ceil(len(train_loader) / accumulation)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, training["warmup_epochs"] * updates,
                                         epochs * updates, training["minimum_lr_ratio"]),
    )
    amp = bool(training["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp,
                                 init_scale=float(training.get('amp_init_scale', 65536)))
    max_overflows = int(training.get('max_consecutive_overflows', 8))
    if max_overflows <= 0:
        raise ValueError('max_consecutive_overflows must be positive')
    successful_updates_total = overflow_updates_total = consecutive_overflows = 0
    start, best, stale = 0, float("inf"), 0
    if checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start, best, stale = checkpoint["epoch"] + 1, checkpoint["best_val_loss"], checkpoint["stale_epochs"]
        torch.set_rng_state(checkpoint["torch_rng"])
        random.setstate(checkpoint["python_rng"])
        generator.set_state(checkpoint["loader_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"]:
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        successful_updates_total = checkpoint.get('successful_updates_total', 0)
        overflow_updates_total = checkpoint.get('overflow_updates_total', 0)
        consecutive_overflows = checkpoint.get('consecutive_overflows', 0)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "provenance.json").write_text(json.dumps(inputs, indent=2))
    probe_samples = []
    probe_count = int(training.get('learning_probe_images', 0))
    if probe_count > 0:
        probe_data = SSDManifestDataset(derived / 'manifests/train.jsonl', training=False)
        available = min(len(probe_data), args.limit) if args.limit else len(probe_data)
        count = min(probe_count, available)
        indices = [i * (available - 1) // max(1, count - 1) for i in range(count)]
        probe_samples = [probe_data[i] for i in indices]
        print(json.dumps(dict(event='learning_probe', split='train', indices=indices)), flush=True)
    for epoch in range(start, epochs):
        if stale >= int(training["early_stopping_patience"]):
            break
        started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"classification": 0.0, "bbox_regression": 0.0}
        seen = 0
        successful_updates = overflow_updates = nonzero_gradient_updates = 0
        probe_before = parameter_probes(model)
        probe_loss_before = learning_probe_loss(model, probe_samples, device) if probe_samples else None
        if probe_samples:
            print(json.dumps(dict(event='probe_before', epoch=epoch+1, loss=probe_loss_before)), flush=True)
        for batch, (images, targets) in enumerate(train_loader):
            images, targets = on_device(images, targets, device)
            group_start = (batch // accumulation) * accumulation * options["batch_size"]
            group_size = min(accumulation * options["batch_size"], len(datasets[0]) - group_start)
            with torch.autocast(device_type=device.type, enabled=amp, dtype=torch.float16):
                losses = model(images, targets)
                loss = sum(losses.values())
            if not torch.isfinite(loss).all():
                raise RuntimeError(f"non-finite loss: epoch {epoch + 1}, batch {batch + 1}")
            scaler.scale(loss * len(images) / group_size).backward()
            if (batch + 1) % accumulation == 0 or batch + 1 == len(train_loader):
                update = optimizer_update(model, optimizer, scheduler, scaler,
                                          training['gradient_clip_norm'])
                if update['updated']:
                    successful_updates += 1
                    successful_updates_total += 1
                    nonzero_gradient_updates += int(update['grad_norm'] > 0)
                    consecutive_overflows = 0
                else:
                    overflow_updates += 1
                    overflow_updates_total += 1
                    consecutive_overflows += 1
                print(json.dumps(dict(event='optimizer_update', epoch=epoch+1, batch=batch+1,
                                      successful_updates=successful_updates,
                                      overflow_updates=overflow_updates, **update)), flush=True)
                if consecutive_overflows >= max_overflows:
                    raise RuntimeError(f'{consecutive_overflows} consecutive AMP overflows; stop for diagnosis')
            for key in sums:
                sums[key] += float(losses[key].detach()) * len(images)
            seen += len(images)
            if batch % 10 == 0:
                print(json.dumps(dict(event="train_progress", epoch=epoch + 1,
                                      batch=batch + 1, batches=len(train_loader),
                                      train_loss=sum(sums.values())/seen,
                                      successful_updates=successful_updates,
                                      overflow_updates=overflow_updates,
                                      amp_scale=scaler.get_scale())), flush=True)
        if successful_updates == 0 or nonzero_gradient_updates == 0:
            raise RuntimeError('epoch had no successful nonzero-gradient updates')
        if any(not torch.isfinite(value).all() for value in model.state_dict().values()
               if value.is_floating_point()):
            raise RuntimeError('non-finite model parameter or buffer before validation/save')
        val = validate(model, val_loader, device)
        val_loss = sum(val.values())
        row = dict(epoch=epoch + 1, train_loss=sum(sums.values()) / seen, val_loss=val_loss,
                   train_classification=sums["classification"] / seen,
                   train_bbox_regression=sums["bbox_regression"] / seen,
                   val_classification=val["classification"], val_bbox_regression=val["bbox_regression"],
                   learning_rate=optimizer.param_groups[0]["lr"], epoch_seconds=time.monotonic() - started,
                   successful_updates=successful_updates, nonzero_gradient_updates=nonzero_gradient_updates,
                   overflow_updates=overflow_updates, amp_scale=scaler.get_scale(),
                   successful_updates_total=successful_updates_total,
                   overflow_updates_total=overflow_updates_total,
                   **parameter_probe_deltas(model, probe_before))
        if probe_samples:
            row.update(probe_loss_before=probe_loss_before,
                       probe_loss_after=learning_probe_loss(model, probe_samples, device))
        improved = val_loss < best - training["early_stopping_min_delta"]
        best, stale = (val_loss, 0) if improved else (best, stale + 1)
        state = dict(model_id=config["model_id"], architecture_revision=ARCHITECTURE_REVISION,
                     epoch=epoch, config=config, provenance=inputs,
                     model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict(),
                     scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                     best_val_loss=best, stale_epochs=stale, torch_rng=torch.get_rng_state(),
                     successful_updates_total=successful_updates_total,
                     overflow_updates_total=overflow_updates_total,
                     consecutive_overflows=consecutive_overflows,
                     python_rng=random.getstate(), loader_rng=generator.get_state(),
                     cuda_rng=torch.cuda.get_rng_state_all() if device.type == "cuda" else [])
        atomic_save(state, output / "last.pt")
        if improved:
            atomic_save(state, output / "best.pt")
        if (epoch + 1) % training["save_period"] == 0:
            atomic_save(state, output / f"epoch_{epoch + 1:03d}.pt")
        with log.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
