#!/usr/bin/env python3
"""Generate provisional physical checkpoints locally; never invent COCO/TRT results."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "model_library/runtime/cache/pruning_matplotlib"))

from model_library.tools.prepare_pruning_portfolio import DEFAULT_OUTPUT, sha256


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def reload_check(args):
    import torch
    from model_library.compat import register_legacy_checkpoint_modules
    from model_library.pruning.local import RawDetector, assert_finite, shapes
    if sha256(args.checkpoint) != args.sha256:
        raise ValueError("Checkpoint SHA mismatch")
    if not args.model_id.endswith("_ssd"):
        register_legacy_checkpoint_modules(args.model_id)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = saved["model"].float().eval()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    sample = torch.rand(1, 3, args.size, args.size)
    with torch.no_grad():
        raw = RawDetector(model, args.model_id)(sample)
        assert_finite(raw)
        output = model([sample[0]]) if args.model_id.endswith("_ssd") else model(sample)
        assert_finite(output)
    print(json.dumps({"status": "fresh_process_forward_passed", "raw_shapes": shapes(raw)}, ensure_ascii=False))


def run(args):
    import torch
    from model_library.pruning.local import (
        RawDetector, assert_finite, detection_loss, estimate_capacity, graph_for,
        macs, profile, prune_round, save_candidate, taylor_scores, train_records,
    )
    from model_library.tools.check_pruning_baselines import load_original
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    records = json.loads((args.portfolio / "originals_manifest.json").read_text())["models"]
    record = next(r for r in records if r["model_id"] == args.model_id)
    run_dir = args.portfolio / "experiments" / args.model_id / args.run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {"model_id": args.model_id, "run_id": args.run_id, "device": args.device,
              "status": "running", "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "original_sha256": record["checkpoint_sha256"], "candidates": [],
              "local_only": True, "recovery_training": "pending", "coco_validation": "pending",
              "tensorrt": "pending_nvidia_device", "seed": 42}
    write_json(run_dir / "status.json", report)
    try:
        model = load_original(args.portfolio, record, args.device)
        view = RawDetector(model, args.model_id).eval()
        for p in view.parameters():
            p.requires_grad_(True)
        example = torch.rand(1, 3, record["input_size"], record["input_size"], device=args.device)
        spatial, excluded = profile(view, example)
        base_macs = macs(view, spatial, excluded)
        base_parameters = sum(p.numel() for p in view.parameters())
        print(f"{args.model_id}: baseline MACs={base_macs:,}, parameters={base_parameters:,}", flush=True)
        pilot = estimate_capacity(view, example)
        # Stay below the safe floor to retain choices for task-sensitive pruning.
        maximum = min(.85, pilot["feasible_reduction"] * .9)
        if maximum < .09:
            raise ValueError("Safe compression span is too small for nine meaningful levels")
        targets = [maximum * level / 9 for level in range(1, 10)]
        report.update(capacity_pilot=pilot, exploration_targets=targets,
                      macs_convention="conv/linear and attention-matmul MACs, batch1, deployed YOLO one2one branch; FLOPs=2*MACs; excludes elementwise/BN/pooling/decode/NMS",
                      baseline_macs=base_macs, baseline_parameters=base_parameters)
        write_json(run_dir / "status.json", report)
        selected = train_records(ROOT / "datasets/UA-DETRAC/derived/manifests/train.jsonl", args.calibration_images)
        write_json(run_dir / "calibration.json", {"split": "train", "records": selected,
                   "manifest_sha256": sha256(ROOT / "datasets/UA-DETRAC/derived/manifests/train.jsonl")})
        print(f"{args.model_id}: safe capacity {pilot['feasible_reduction']:.1%}, final exploratory target {maximum:.1%}", flush=True)
        history = []
        previous_macs = base_macs
        for level, target in enumerate(targets[:args.levels], start=1):
            target_macs = int(base_macs * (1 - target))
            rounds = 0
            while macs(view, spatial, excluded) > target_macs:
                current_macs = macs(view, spatial, excluded)
                intermediate = max(target_macs, current_macs - int(base_macs * .04))
                scores, losses = taylor_scores(view, selected, args.device, record["input_size"])
                operations = prune_round(view, example, scores, intermediate, spatial, excluded, level / 9)
                rounds += 1
                history.append({"level": level, "round": rounds, "task_losses": losses, "operations": operations})
                write_json(run_dir / "pruning_history.json", {"rounds": history})
                print(f"{args.model_id} P{level:02d} round {rounds}: reduction={1-macs(view, spatial, excluded)/base_macs:.2%}, groups={len(operations)}", flush=True)
                if rounds > 100:
                    raise ValueError("Failed to reach target within 100 pruning rounds")
            current_macs = macs(view, spatial, excluded)
            if current_macs >= previous_macs:
                raise ValueError("Repeated/unchanged structure: refusing to label a duplicate level")
            previous_macs = current_macs
            with torch.no_grad():
                output = model([example[0]]) if args.model_id.endswith("_ssd") else model(example)
                assert_finite(output)
            view.zero_grad(set_to_none=True)
            loss = detection_loss(model, args.model_id, selected[0], args.device, record["input_size"])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite post-pruning detection loss")
            loss.backward()
            if not any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()):
                raise ValueError("No post-pruning gradients")
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError("Non-finite post-pruning gradients")
            candidate = {"model_id": args.model_id, "level": level, "target_macs_reduction": target,
                         "actual_macs_reduction": 1 - current_macs / base_macs,
                         "macs": current_macs, "flops": current_macs * 2,
                         "parameters": sum(p.numel() for p in model.parameters()),
                         "status": "physical_pruned_unfinetuned", "coco_metrics": None,
                         "recovery_training": "pending", "tensorrt": "pending_nvidia_device",
                         "input_size": record["input_size"], "source_sha256": record["checkpoint_sha256"],
                         "post_prune_detection_loss": float(loss.detach()), "backward_smoke_passed": True,
                         "calibration_images_per_round": len(selected)}
            path = args.portfolio / "models" / f"{args.model_id}__p{level:02d}__{args.run_id}.pt"
            saved = save_candidate(view, path, candidate, example)
            candidate.update({k: v for k, v in saved.items() if k != "model_spec"})
            candidate["checkpoint"] = str(path.relative_to(args.portfolio))
            validation = subprocess.run([sys.executable, __file__, "--reload-check", "--checkpoint", str(path),
                                        "--sha256", saved["checkpoint_sha256"], "--model-id", args.model_id,
                                        "--size", str(record["input_size"]), "--threads", str(args.threads)],
                                       text=True, capture_output=True, timeout=240)
            (run_dir / f"p{level:02d}_reload.log").write_text(validation.stdout + validation.stderr)
            if validation.returncode:
                raise RuntimeError("Fresh-process reload failed: " + validation.stderr[-2000:])
            candidate["fresh_process_forward_passed"] = True
            write_json(run_dir / f"p{level:02d}_model_spec.json", saved["model_spec"])
            report["candidates"].append(candidate)
            write_json(run_dir / "status.json", report)
            print(f"{args.model_id} P{level:02d} SAVED and fresh-process checked: {path.name}", flush=True)
        report["status"] = "local_physical_candidates_complete" if args.levels == 9 else "local_pilot_complete"
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        raise
    finally:
        report["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        write_json(run_dir / "status.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", default="local_r1")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--calibration-images", type=int, default=8)
    parser.add_argument("--levels", type=int, default=9, choices=range(1, 10))
    parser.add_argument("--reload-check", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--size", type=int)
    args = parser.parse_args()
    if args.calibration_images < 2:
        parser.error("Taylor scores require multiple real training images")
    if args.reload_check:
        reload_check(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
