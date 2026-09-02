"""V3 raw-only pruning contracts, immutable evidence and dependency replay."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch
import torch_pruning as tp

from model_library.pruning.local import RawDetector, graph_for, convolutions, macs, profile
from model_library.pruning.yolo_v2 import write_json, valid_group
from model_library.tools.check_pruning_baselines import load_original
from model_library.tools.prepare_pruning_portfolio import sha256
from model_library.data_contract import manifest_summary
from model_library.runtime import VAL_CONTRACT

ROOT = Path(__file__).resolve().parents[3]
FAMILIES = ("yolo26_native", "yolo26_mnv4", "yolo26_effv2s")
FIELDS = ("AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
          "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large",
          "images", "ground_truth_boxes", "detections")
CONFIG = {"schema_version": 1, "gradient_updates": 0, "bn_recalibration": False,
          "distillation": False, "seed": 42, "score_images": 256, "probe_images": 1024,
          "step_macs_fraction": .005, "minimum_step_macs_fraction": .00125,
          "per_operation_channel_cap": .05, "layer_caps": [.2, .3, .4, .5],
          "full_val_min_ap": .10, "full_val_min_ar100": .20,
          "probe_min_ap_retention": .25, "probe_min_ar_retention": .30,
          "max_step_retention_drop": .05, "max_anchors_per_family": 18,
          "max_extra_full_checks": 6, "required_pruned_levels": 9,
          "initial_macs_limits": {"yolo26_native": .20, "yolo26_mnv4": .11, "yolo26_effv2s": .18},
          "formal_precision": "FP32, TF32 disabled", "input_size": 640,
          "batch_sizes": {"yolo26_native": 32, "yolo26_mnv4": 16, "yolo26_effv2s": 16}}


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def fingerprint(model):
    """Exact parameters and persistent buffers: catches accidental BN/training updates."""
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def quality(metrics):
    return (metrics["AP50_95"] >= CONFIG["full_val_min_ap"] and
            metrics["AR_max100"] >= CONFIG["full_val_min_ar100"])


def probe_accept(previous, current, baseline):
    for key, floor in (("AP50_95", CONFIG["probe_min_ap_retention"]),
                       ("AR_max100", CONFIG["probe_min_ar_retention"])):
        if current[key] < baseline[key] * floor:
            return False, "below_probe_retention_floor"
        if previous[key] - current[key] > baseline[key] * CONFIG["max_step_retention_drop"]:
            return False, "step_accuracy_cliff"
    return True, "accepted"


def initialize(portfolio, old):
    for name in ("models", "experiments", "validation", "manifests"):
        (portfolio / name).mkdir(parents=True, exist_ok=True)
    config_path = portfolio / "manifests/config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != CONFIG:
            raise ValueError("Existing V3 protocol differs; create a version instead")
    else:
        write_json(config_path, CONFIG)
    originals = json.loads((old / "originals_manifest.json").read_text())
    assert {r["model_id"] for r in originals["models"]} == set(FAMILIES)
    for r in originals["models"]:
        source, dest = old / r["copy"], portfolio / r["copy"]
        assert sha256(source) == r["checkpoint_sha256"]
        if not dest.exists():
            shutil.copy2(source, dest)
        assert sha256(dest) == r["checkpoint_sha256"]
    write_json(portfolio / "originals_manifest.json", originals)
    for name, expected in (("score", 256), ("probe", 1024)):
        source = old / "manifests" / f"{name}.jsonl"
        dest = portfolio / "manifests" / source.name
        if not dest.exists():
            shutil.copy2(source, dest)
        assert sha256(dest) == sha256(source)
        rows = [json.loads(x) for x in dest.read_text().splitlines()]
        assert len(rows) == expected
    train = ROOT / "datasets/UA-DETRAC/derived/manifests/train.jsonl"
    val = ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl"
    assert manifest_summary(val) == VAL_CONTRACT
    provenance = json.loads((old / "manifests/data_verified.json").read_text())
    assert manifest_summary(train) == provenance["train"]
    train_rows = [json.loads(x) for x in train.read_text().splitlines()]
    train_names = {(r["sequence"], r["file_name"]) for r in train_rows}
    image_hashes = json.loads((ROOT / "model_library/runtime/records/data/train_files_sha256.json").read_text())
    selected = set()
    for name in ("score", "probe"):
        for r in map(json.loads, (portfolio / "manifests" / f"{name}.jsonl").read_text().splitlines()):
            key = (r["sequence"], r["file_name"])
            assert key in train_names and key not in selected
            selected.add(key)
            path = Path(r["image_path"])
            assert sha256(path) == image_hashes[str(path.relative_to(ROOT))]
    write_json(portfolio / "manifests/data_verified.json", {
        "train": manifest_summary(train), "val": VAL_CONTRACT, "subsets_disjoint": True,
        "selected_images_hash_verified": len(selected), "full_dataset_prior_proof": str(old / "manifests/data_verified.json"),
        "old_dataset_proof_sha256": sha256(old / "manifests/data_verified.json")})
    return originals["models"]


def evaluate(portfolio, model_id, checkpoint, expected_sha, tag, formal=True, activity_path=None, batch_size=None):
    if sha256(checkpoint) != expected_sha:
        raise ValueError("Untrusted checkpoint")
    manifest = ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl" if formal else portfolio / "manifests/probe.jsonl"
    output = portfolio / ("validation" if formal else "experiments/probes") / tag
    marker = output / "verified_artifacts.json"
    if marker.exists():
        proof = json.loads(marker.read_text())
        assert proof["checkpoint_sha256"] == expected_sha
        assert proof["manifest_sha256"] == sha256(manifest)
        for name, digest in proof["files"].items():
            assert sha256(output / name) == digest
        return proof["metrics"]
    if output.exists():
        raise FileExistsError(f"Incomplete evaluation evidence must be inspected: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if formal:
        assert manifest_summary(manifest) == VAL_CONTRACT
    command = [sys.executable, str(ROOT / "model_library/sourcecode/tools/evaluate_yolo_coco.py"),
               "--checkpoint", str(checkpoint), "--model-id", model_id, "--manifest", str(manifest),
               "--output-dir", str(output), "--device", "0", "--image-size", "640", "--batch-size",
               str(batch_size or CONFIG["batch_sizes"][model_id]), "--workers", "4"]
    write_json(activity_path or portfolio / "activity.json", {"status": "evaluating", "formal": formal, "tag": tag,
               "model_id": model_id, "command": command, "started_at": now()})
    started = time.monotonic()
    with (output.parent / (tag + ".log")).open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=os.environ | {"ALDPM_STRICT_FP32": "1", "PYTHONUNBUFFERED": "1"})
    metrics = json.loads((output / "metrics.json").read_text())
    assert all(k in metrics for k in FIELDS)
    assert all(__import__('math').isfinite(metrics[k]) for k in FIELDS)
    if formal:
        assert metrics["images"] == VAL_CONTRACT["images"]
        assert metrics["ground_truth_boxes"] == VAL_CONTRACT["ground_truth_boxes"]
    assert sha256(checkpoint) == expected_sha
    write_json(marker, {"formal": formal, "model_id": model_id, "tag": tag, "metrics": metrics,
        "checkpoint": str(checkpoint.relative_to(portfolio)), "checkpoint_sha256": expected_sha,
        "manifest_sha256": sha256(manifest), "command": command, "finished_at": now(),
        "seconds": time.monotonic() - started, "quality_passed": quality(metrics) if formal else None,
        "files": {name: sha256(output / name) for name in ("metrics.json", "ground_truth.coco.json", "detections.coco.json")}})
    print(json.dumps({"tag": tag, "formal": formal, "AP50_95": metrics["AP50_95"],
                      "AR100": metrics["AR_max100"], "quality": quality(metrics) if formal else None}), flush=True)
    return metrics


def replay(portfolio, original, operations, device="cuda:0"):
    view = RawDetector(load_original(portfolio, original, device), original["model_id"]).eval()
    example = torch.rand(1, 3, 640, 640, device=device)
    spatial, excluded = profile(view, example)
    widths = {m: m.out_channels for m in convolutions(view).values()}
    for op in operations:
        named = dict(view.named_modules())
        graph = graph_for(view, example)
        group = graph.get_pruning_group(named[op["root"]], tp.prune_conv_out_channels, idxs=op["indices"])
        if not valid_group(view, group, graph, widths, cap=.5):
            raise ValueError("Replay violates protected interfaces or maximum channel cap")
        assert macs(view, spatial, excluded) == op["before_macs"]
        group.prune()
        assert macs(view, spatial, excluded) == op["after_macs"]
    return view, example
