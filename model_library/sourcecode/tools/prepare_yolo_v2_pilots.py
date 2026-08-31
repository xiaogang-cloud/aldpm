#!/usr/bin/env python3
"""Create conservative raw/BN pilot structures, without training any checkpoint."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))

import numpy as np
from PIL import Image
import torch
from torch import nn
from ultralytics.data.augment import LetterBox
from model_library.pruning.local import RawDetector, convolutions, profile, macs, save_candidate, taylor_scores
from model_library.pruning.yolo_v2 import prune_to, shape_signature, write_json
from model_library.tools.check_pruning_baselines import load_original
from model_library.tools.prepare_pruning_portfolio import sha256


def bn_calibrate(model, records, batch_size=16):
    model.eval()
    modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    momentum = [m.momentum for m in modules]
    for m in modules:
        m.reset_running_stats()
        m.momentum = None
        m.train()
    device = next(model.parameters()).device
    transform = LetterBox(new_shape=(640, 640), auto=False)
    try:
        with torch.no_grad():
            for start in range(0, len(records), batch_size):
                images = []
                for row in records[start:start + batch_size]:
                    with Image.open(row["image_path"]) as image:
                        array = transform(image=np.asarray(image.convert("RGB")))
                        images.append(torch.from_numpy(array.copy()).permute(2, 0, 1))
                model(torch.stack(images).to(device).float().div_(255))
    finally:
        model.eval()
        for m, value in zip(modules, momentum):
            m.momentum = value


def probe(model_id, checkpoint, manifest, output):
    if (output / "metrics.json").exists():
        return json.loads((output / "metrics.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, str(ROOT / "model_library/sourcecode/tools/evaluate_yolo_coco.py"),
               "--checkpoint", str(checkpoint), "--model-id", model_id, "--manifest", str(manifest),
               "--output-dir", str(output), "--device", "0", "--batch-size", "16", "--workers", "4"]
    with (output.parent / (output.name + ".log")).open("w") as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env=os.environ | {"ALDPM_STRICT_FP32": "1"})
    result = json.loads((output / "metrics.json").read_text())
    write_json(output / "provenance.json", {"split": "train_probe", "formal_validation": False,
               "checkpoint_sha256": sha256(checkpoint), "manifest_sha256": sha256(manifest), "command": command})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portfolio", type=Path, required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--capacity", type=Path, required=True)
    args = p.parse_args()
    portfolio = args.portfolio
    run = portfolio / "experiments" / args.model_id / "pilot_structures"
    run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    record = next(r for r in json.loads((portfolio / "originals_manifest.json").read_text())["models"] if r["model_id"] == args.model_id)
    cap = next(r for r in json.loads(args.capacity.read_text()) if r["model_id"] == args.model_id)
    records = lambda name: [json.loads(x) for x in (portfolio / "manifests" / (name + ".jsonl")).read_text().splitlines()]
    score_records, bn_records = records("score"), records("bn")
    baseline = probe(args.model_id, portfolio / record["copy"], portfolio / "manifests/probe.jsonl", run / "p00_probe")
    view = RawDetector(load_original(portfolio, record, "cuda:0"), args.model_id).eval()
    for param in view.parameters():
        param.requires_grad_(True)
    example = torch.rand(1, 3, 640, 640, device="cuda:0")
    spatial, excluded = profile(view, example)
    base = macs(view, spatial, excluded)
    assert base == cap["base_macs"]
    widths = {m: m.out_channels for m in convolutions(view).values()}
    original_head = shape_signature(view.network.model[-1])
    report = {"model_id": args.model_id, "source_sha256": record["checkpoint_sha256"],
              "baseline_probe": baseline, "capacity": cap, "layer_cap": .2, "candidates": [],
              "status": "generating", "calibration": {"score": 256, "bn": 1024, "probe": 1024}}
    write_json(run / "status.json", report)
    history = []
    last = base
    for level in (1, 5, 9):
        target = base - int(cap["capacity_macs"] * level / 10)
        scores, losses = taylor_scores(view, score_records, "cuda:0", 640)
        operations = prune_to(view, example, scores, target, widths, spatial, excluded, base)
        actual = macs(view, spatial, excluded)
        if actual >= last:
            raise ValueError("No distinct lower-MAC structure; refusing duplicate pilot")
        last = actual
        assert shape_signature(view.network.model[-1]) == original_head
        history += operations
        candidate = {"model_id": args.model_id, "level": level, "macs": actual,
                     "parameters": sum(p.numel() for p in view.parameters()),
                     "actual_macs_reduction": 1 - actual / base, "source_sha256": record["checkpoint_sha256"],
                     "status": "raw_pruned", "taylor_losses": losses, "operations_from_original": history.copy()}
        raw = run / f"p{level:02d}_raw.pt"
        save_candidate(view, raw, candidate, example)
        candidate["raw_checkpoint"] = str(raw)
        candidate["raw_sha256"] = sha256(raw)
        # The raw chain receives neither BN updates nor gradient updates. Each
        # recovery starts independently from its original-weight channel subset.
        calibrated = copy.deepcopy(view).eval()
        bn_calibrate(calibrated.network, bn_records)
        bn = run / f"p{level:02d}_bn.pt"
        save_candidate(calibrated, bn, candidate | {"status": "bn_recalibrated"}, example)
        del calibrated
        torch.cuda.empty_cache()
        candidate["bn_checkpoint"] = str(bn)
        candidate["bn_sha256"] = sha256(bn)
        candidate["raw_probe"] = probe(args.model_id, raw, portfolio / "manifests/probe.jsonl", run / f"p{level:02d}_raw_probe")
        candidate["bn_probe"] = probe(args.model_id, bn, portfolio / "manifests/probe.jsonl", run / f"p{level:02d}_bn_probe")
        for state in ("raw_probe", "bn_probe"):
            metrics = candidate[state]
            if metrics["AP50_95"] < baseline["AP50_95"] * .2 or metrics["AR_max100"] < baseline["AR_max100"] * .2:
                candidate["status"] = "rejected_collapsed"
                report["candidates"].append(candidate)
                report["status"] = "stopped_collapsed_pilot"
                write_json(run / "status.json", report)
                raise ValueError("Pilot collapse: stop before training deeper levels")
        candidate["status"] = "ready_for_finetune"
        report["candidates"].append(candidate)
        write_json(run / "status.json", report)
        print(json.dumps({"model_id": args.model_id, "level": level, "mac_reduction": candidate["actual_macs_reduction"],
                          "raw_AP": candidate["raw_probe"]["AP50_95"], "bn_AP": candidate["bn_probe"]["AP50_95"]}), flush=True)
    report["status"] = "three_pilots_ready"
    write_json(run / "status.json", report)


if __name__ == "__main__":
    main()
