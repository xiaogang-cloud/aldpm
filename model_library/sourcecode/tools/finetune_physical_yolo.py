#!/usr/bin/env python3
"""Fixed-budget recovery of an existing physical model, never YAML reconstruction."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from ultralytics.models.yolo.detect import DetectionTrainer
from model_library.compat import register_legacy_checkpoint_modules
from model_library.pruning.local import RawDetector, save_candidate
from model_library.pruning.yolo_v2 import shape_signature, write_json
from model_library.tools.prepare_pruning_portfolio import sha256


class PhysicalTrainer(DetectionTrainer):
    def get_model(self, *args, **kwargs):
        raise RuntimeError("YAML reconstruction is forbidden for a physical checkpoint")

    def _build_train_pipeline(self):
        if getattr(self, "_pipeline_built", False):
            raise ValueError("OOM/rebuild would change fixed batch budget; stopping run")
        self._pipeline_built = True
        super()._build_train_pipeline()

    def _setup_train(self):
        torch.cuda.reset_peak_memory_stats()
        signature = shape_signature(self.model)
        parameter_ids = {id(p) for p in self.model.parameters()}
        super()._setup_train()
        assert signature == shape_signature(self.model), "Training rebuilt pruned widths"
        optimized = {id(p) for group in self.optimizer.param_groups for p in group["params"]}
        trainable_ids = {id(p) for p in self.model.parameters() if p.requires_grad}
        assert trainable_ids <= optimized <= parameter_ids
        assert {id(p) for p in self.model.parameters()} == parameter_ids
        assert len(self.train_loader.dataset) == self.expected_images
        write_json(self.save_dir / "structure_verified.json", {
            "status": "passed", "parameters": sum(p.numel() for p in self.model.parameters()),
            "shapes": signature, "training_images": len(self.train_loader.dataset),
            "batch_size": self.batch_size, "nbs": self.args.nbs,
            "yaml_rebuilt": False, "actual_parameters_owned_by_optimizer": True})

    def optimizer_step(self):
        if not torch.isfinite(self.loss).all():
            raise ValueError("Non-finite loss; refusing recovery/restart")
        self.scaler.unscale_(self.optimizer)
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10., error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)
        self.ema.update(self.model)
        self.optimizer_steps = getattr(self, "optimizer_steps", 0) + 1
        if self.optimizer_steps % 20 == 0:
            write_json(self.save_dir / "progress.json", {
                "epoch": self.epoch + 1, "epochs": self.epochs, "optimizer_steps": self.optimizer_steps,
                "loss": float(self.loss.detach()), "grad_norm": float(norm),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "status": "training",
                "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved()})

    def validate(self):
        # No held-out validation participates in training or checkpoint selection.
        fitness = -float(self.loss.detach())
        self.best_fitness = fitness
        return {}, fitness

    def _handle_nan_recovery(self, epoch):
        if not torch.isfinite(self.loss).all():
            raise ValueError("Non-finite loss")
        return False

    def save_model(self):
        ema = copy.deepcopy(self.ema.ema).float().cpu().eval()
        if hasattr(ema, "criterion"):
            delattr(ema, "criterion")
        for value in ema.state_dict().values():
            if not torch.isfinite(value).all():
                raise ValueError("Non-finite EMA; no clamping or FP16 serialization permitted")
        path = self.wdir / f"epoch{self.epoch + 1:02d}.pt"
        if path.exists():
            raise FileExistsError(path)
        torch.save({"format": "aldpm_physical_module_v1", "model_id": self.model_id,
                    "model": ema, "epoch": self.epoch + 1, "train_args": vars(self.args),
                    "optimizer_steps": self.optimizer_steps, "source_sha256": self.source_sha256}, path)
        # A single full-precision recovery state is retained, separate from models.
        temporary = self.wdir / "recovery.tmp"
        torch.save({"model": self.model.state_dict(), "ema": self.ema.ema.state_dict(),
                    "optimizer": self.optimizer.state_dict(), "epoch": self.epoch,
                    "scheduler": self.scheduler.state_dict(), "scaler": self.scaler.state_dict(),
                    "updates": self.ema.updates, "args": vars(self.args)}, temporary)
        temporary.replace(self.wdir / "recovery.pt")
        write_json(self.save_dir / f"epoch{self.epoch + 1:02d}.json", {
            "epoch": self.epoch + 1, "checkpoint": str(path), "sha256": sha256(path),
            "train_losses": {k: float(v) for k, v in self.tloss.items()},
            "optimizer_steps": self.optimizer_steps, "precision": "FP32 (TF32 allowed)"})
        return True

    def final_eval(self):
        # The canonical evaluator is invoked by the orchestrator, in a fresh process.
        return


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, required=True)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--expected-images", type=int, default=67318)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.output.exists():
        p.error("output already exists")
    if sha256(args.checkpoint) != args.sha256:
        p.error("checkpoint SHA mismatch")
    register_legacy_checkpoint_modules(args.model_id)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("format") != "aldpm_physical_module_v1" or checkpoint["model_id"] != args.model_id:
        p.error("wrong physical checkpoint")
    model = checkpoint["model"].float()
    if hasattr(model, "criterion"):
        delattr(model, "criterion")
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    trainer = PhysicalTrainer(overrides=dict(
        model=str(args.checkpoint), data=str(args.data), project=str(args.output.parent), name=args.output.name,
        device="0", epochs=args.epochs, batch=args.batch_size, nbs=128, imgsz=640, workers=args.workers,
        optimizer="AdamW", lr0=.0001, lrf=.1, momentum=.9, weight_decay=.0005,
        warmup_epochs=.25, warmup_bias_lr=.0001, cos_lr=True, amp=False,
        seed=42, deterministic=True, pretrained=False, resume=False, val=False,
        cache=False, plots=False, save=True, save_period=1, patience=0, exist_ok=False,
        mosaic=1., close_mosaic=1, mixup=0., fliplr=.5, hsv_h=.015, hsv_s=.7, hsv_v=.4,
        degrees=0., translate=.1, scale=.5, shear=0., perspective=0., fraction=1.,
        max_det=100, compile=False))
    trainer.model = model
    trainer.model_id = args.model_id
    trainer.source_sha256 = args.sha256
    trainer.expected_images = args.expected_images
    trainer.optimizer_steps = 0
    # This callback makes NaN loss fatal even on non-optimizer accumulation steps.
    def finite_batch(t):
        if not torch.isfinite(t.loss).all():
            raise ValueError("Non-finite batch loss")
    trainer.add_callback("on_train_batch_end", finite_batch)
    trainer.train()
    if trainer.epoch + 1 != args.epochs:
        raise ValueError("Incomplete epoch budget")
    if trainer.optimizer_steps < 1:
        raise ValueError("No optimizer update: insufficient samples for effective batch")
    output = args.output / "finetuned.pt"
    view = RawDetector(trainer.ema.ema.float().eval(), args.model_id)
    example = torch.rand(1, 3, 640, 640, device=next(view.parameters()).device)
    saved = save_candidate(view, output, {"epochs": args.epochs, "source_sha256": args.sha256,
                           "selection": "fixed last epoch FP32 EMA", "train_images": args.expected_images}, example)
    assert shape_signature(view.network) == shape_signature(model)
    write_json(args.output / "completed.json", {k: v for k, v in saved.items() if k != "model_spec"} |
               {"checkpoint": str(output), "epochs": args.epochs, "optimizer_steps": trainer.optimizer_steps,
                "status": "complete", "training_images": args.expected_images, "source_sha256": args.sha256,
                "peak_memory_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_memory_reserved_bytes": torch.cuda.max_memory_reserved()})


if __name__ == "__main__":
    main()
