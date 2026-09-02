#!/usr/bin/env python3
"""Build and validate ten-level physical-pruning families for MIO-TCD.

P00 is a byte-identical baseline copy. P01-P09 are selected from a larger
task-loss Taylor candidate pool, and every advertised level must pass a full
22,000-image COCO validation with AP50:95 >= 0.20.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "model_library/runtime/cache/pruning_ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "model_library/runtime/cache/pruning_matplotlib"))
os.environ["ALDPM_STRICT_FP32"] = "1"

FIELDS = (
    "AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large",
    "images", "ground_truth_boxes", "detections",
)
MODEL_IDS = (
    "vgg19_ssd", "resnet50_ssd", "yolo26_native", "yolo26_mnv4", "yolo26_effv2s",
)
MAX_REDUCTIONS = {
    # Conservative ceilings derived from the completed UA-DETRAC portfolio.
    # The larger candidate pool permits backing off after real MIO-TCD full val.
    "vgg19_ssd": 0.70,
    "resnet50_ssd": 0.30,
    "yolo26_native": 0.10,
    "yolo26_mnv4": 0.11,
    "yolo26_effv2s": 0.18,
}
INPUT_SIZES = {"vgg19_ssd": 416, "resnet50_ssd": 416,
               "yolo26_native": 640, "yolo26_mnv4": 640, "yolo26_effv2s": 640}
SOURCE_CHECKPOINTS = {
    "vgg19_ssd": "model_library/logs/miotcd_binary/vgg19_ssd/best.pt",
    "resnet50_ssd": "model_library/logs/miotcd_binary/resnet50_ssd/best.pt",
    "yolo26_native": "model_library/logs/miotcd_binary/yolo26_native/weights/best.pt",
    "yolo26_mnv4": "model_library/logs/miotcd_binary/yolo26_mnv4/weights/best.pt",
    "yolo26_effv2s": "model_library/logs/miotcd_binary/yolo26_effv2s/weights/best.pt",
}
BASELINE_VALIDATIONS = {
    "vgg19_ssd": "model_library/logs/miotcd_binary/vgg19_ssd/validation_coco_best_after_epoch24_stop",
    "resnet50_ssd": "model_library/logs/miotcd_binary/resnet50_ssd/validation_coco_best_epoch13",
    "yolo26_native": "model_library/logs/miotcd_binary/yolo26_native/validation_coco_best_after_epoch23_stop",
    "yolo26_mnv4": "model_library/logs/miotcd_binary/yolo26_mnv4/validation_coco_best",
    "yolo26_effv2s": "model_library/logs/miotcd_binary/yolo26_effv2s/validation_coco_best",
}
CLASS_NAMES = ["car", "other_motor_vehicle"]
MIN_AP = 0.20
EXPECTED_IMAGES = 22000
EXPECTED_BOXES = 67647


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if sha256(destination) != sha256(source):
            raise ValueError(f"existing destination differs: {destination}")
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def link_tree(source: Path, destination: Path) -> None:
    if not source.is_dir():
        raise FileNotFoundError(source)
    destination.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if item.is_file():
            link_or_copy(item, destination / item.name)


def quarantine(path: Path, reason: str) -> Path:
    """Move an incomplete artifact aside without destroying evidence."""
    stamp = time.strftime("%Y%m%dT%H%M%S")
    destination = path.with_name(f"{path.name}.{reason}-{stamp}")
    counter = 1
    while destination.exists():
        destination = path.with_name(f"{path.name}.{reason}-{stamp}-{counter}")
        counter += 1
    path.replace(destination)
    return destination


def evaluation_paths(args, tag: str, formal: bool) -> tuple[Path, Path]:
    """Return physical output and stable portfolio link for one evaluation."""
    canonical = args.portfolio / ("validation" if formal else "probes") / tag
    if not formal or args.scratch_root is None:
        return canonical, canonical
    scratch = args.scratch_root.resolve() / "formal" / args.model_id / tag
    if canonical.is_symlink():
        if canonical.resolve() != scratch:
            raise ValueError(f"formal validation symlink points elsewhere: {canonical}")
    elif canonical.exists():
        # Preserve compatibility with a run begun before formal scratch support.
        return canonical, canonical
    return scratch, canonical


def ensure_evaluation_link(output: Path, canonical: Path) -> None:
    if output == canonical:
        return
    canonical.parent.mkdir(parents=True, exist_ok=True)
    if canonical.is_symlink():
        if canonical.resolve() != output.resolve():
            raise ValueError(f"evaluation link points elsewhere: {canonical}")
        return
    if canonical.exists():
        raise FileExistsError(f"evaluation link target already exists: {canonical}")
    canonical.symlink_to(output, target_is_directory=True)


def scratch_cleanup(args, run: Path) -> dict:
    """Remove non-deliverable search artifacts after final files are verified."""
    if args.scratch_root is None:
        return {"enabled": False, "removed_bytes": 0, "removed_paths": 0}
    manifest_path = run / "final_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or len(manifest.get("models", [])) != 10:
        raise ValueError("scratch cleanup requires a completed ten-model manifest")
    for row in manifest["models"]:
        checkpoint = args.portfolio / row["checkpoint"]
        validation = args.portfolio / row["validation"]
        if not checkpoint.is_file() or sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError("refusing scratch cleanup before final checkpoint verification")
        for name in ("metrics.json", "performance.json", "ground_truth.coco.json", "detections.coco.json"):
            if not (validation / name).is_file():
                raise ValueError("refusing scratch cleanup before final validation verification")

    scratch = args.scratch_root.resolve()
    targets = [scratch / "candidates" / args.model_id, scratch / "formal" / args.model_id]
    targets += sorted((scratch / "probes").glob(f"{args.model_id}__c*")) if (scratch / "probes").is_dir() else []
    removed_bytes = removed_paths = 0
    for target in targets:
        if not target.exists() and not target.is_symlink():
            continue
        if target.is_dir() and not target.is_symlink():
            removed_bytes += sum(path.stat().st_size for path in target.rglob("*") if path.is_file())
            shutil.rmtree(target)
        else:
            if target.is_file():
                removed_bytes += target.stat().st_size
            target.unlink()
        removed_paths += 1
    for link in sorted((args.portfolio / "validation").glob(f"{args.model_id}__c*")):
        if link.is_symlink():
            link.unlink()
    candidate_link = run / "candidates"
    if candidate_link.is_symlink() and not candidate_link.exists():
        candidate_link.unlink()
    return {"enabled": True, "removed_bytes": removed_bytes, "removed_paths": removed_paths,
            "finished_at": now()}


def manifest_contract(path: Path) -> dict:
    images = boxes = 0
    label_counts: dict[int, int] = {}
    seen = set()
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = (row["sequence"], row["file_name"])
            if key in seen:
                raise ValueError(f"duplicate manifest identity: {key}")
            seen.add(key)
            labels = row.get("labels", [1] * len(row["boxes"]))
            if len(labels) != len(row["boxes"]):
                raise ValueError("manifest labels/boxes length mismatch")
            if any(int(label) not in (1, 2) for label in labels):
                raise ValueError("MIO-TCD labels must be one-based class IDs 1 or 2")
            images += 1
            boxes += len(row["boxes"])
            for label in labels:
                label_counts[int(label)] = label_counts.get(int(label), 0) + 1
    return {"sha256": sha256(path), "images": images, "ground_truth_boxes": boxes,
            "label_counts": label_counts}


def prepare_subsets(portfolio: Path, train_manifest: Path, score_images: int, probe_images: int) -> None:
    manifest_dir = portfolio / "manifests"
    score_path, probe_path = manifest_dir / "score.jsonl", manifest_dir / "probe.jsonl"
    if score_path.exists() and probe_path.exists():
        return
    rows = [line for line in train_manifest.read_text().splitlines() if line.strip()]
    needed = score_images + probe_images
    if needed > len(rows):
        raise ValueError("not enough training records for disjoint score/probe subsets")
    order = list(range(len(rows)))
    random.Random(42).shuffle(order)
    selected = order[:needed]
    manifest_dir.mkdir(parents=True, exist_ok=True)
    score_path.write_text("\n".join(rows[index] for index in selected[:score_images]) + "\n")
    probe_path.write_text("\n".join(rows[index] for index in selected[score_images:]) + "\n")
    write_json(manifest_dir / "subsets.json", {
        "seed": 42, "source": str(train_manifest), "source_contract": manifest_contract(train_manifest),
        "score": manifest_contract(score_path), "probe": manifest_contract(probe_path),
        "disjoint": True,
    })


def originals(portfolio: Path) -> list[dict]:
    path = portfolio / "originals_manifest.json"
    return json.loads(path.read_text())["models"] if path.exists() else []


def prepare_family(args) -> None:
    portfolio = args.portfolio.resolve()
    source = (ROOT / (args.checkpoint or SOURCE_CHECKPOINTS[args.model_id])).resolve()
    baseline = (ROOT / (args.baseline_validation or BASELINE_VALIDATIONS[args.model_id])).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    metrics_path = baseline / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"canonical baseline validation is not complete: {baseline}")
    metrics = json.loads(metrics_path.read_text())
    if metrics["images"] != EXPECTED_IMAGES or metrics["ground_truth_boxes"] != EXPECTED_BOXES:
        raise ValueError("baseline validation does not match fixed MIO-TCD validation")
    destination = portfolio / "models" / f"{args.model_id}__p00__original.pt"
    link_or_copy(source, destination)
    record = {
        "model_id": args.model_id, "source": str(source),
        "copy": str(destination.relative_to(portfolio)), "checkpoint_sha256": sha256(source),
        "bytes": source.stat().st_size, "input_size": INPUT_SIZES[args.model_id],
        "baseline_validation_source": str(baseline), "metrics": metrics,
    }
    portfolio.mkdir(parents=True, exist_ok=True)
    with (portfolio / "prepare.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = [row for row in originals(portfolio) if row["model_id"] != args.model_id]
        records.append(record)
        write_json(portfolio / "originals_manifest.json", {
            "schema_version": 1, "models": sorted(records, key=lambda x: x["model_id"]),
        })
    target_validation = portfolio / "validation" / f"{args.model_id}__p00"
    link_tree(baseline, target_validation)
    prepare_subsets(portfolio, args.train_manifest, args.score_images, args.probe_images)
    val_contract = manifest_contract(args.val_manifest)
    if (val_contract["images"], val_contract["ground_truth_boxes"]) != (EXPECTED_IMAGES, EXPECTED_BOXES):
        raise ValueError("fixed MIO-TCD validation contract changed")
    write_json(portfolio / "manifests" / "data_verified.json", {
        "dataset": "MIO-TCD Localization car vs other motor vehicle", "classes": CLASS_NAMES,
        "train": manifest_contract(args.train_manifest), "val": val_contract,
        "official_test_used": False, "prepared_at": now(),
    })
    print(json.dumps(record, ensure_ascii=False, indent=2))


def run_evaluation(args, checkpoint: Path, digest: str, tag: str, formal: bool, batch_size: int) -> dict:
    output, canonical = evaluation_paths(args, tag, formal)
    record_path = output / "record.json"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["checkpoint_sha256"] != digest:
            raise ValueError(f"cached evaluation checkpoint differs: {output}")
        for name, expected in record["files"].items():
            if sha256(output / name) != expected:
                raise ValueError(f"cached evaluation artifact differs: {output / name}")
        ensure_evaluation_link(output, canonical)
        return record["metrics"]
    if output.exists():
        if not args.resume:
            raise FileExistsError(f"incomplete evaluation must be inspected: {output}")
        preserved = quarantine(output, "incomplete")
        print(json.dumps({"preserved_incomplete_evaluation": str(preserved)}), flush=True)
    manifest = args.val_manifest if formal else args.portfolio / "manifests" / "probe.jsonl"
    command = [
        sys.executable, str(ROOT / "model_library/sourcecode/tools/evaluate_pruned_candidate.py"),
        "--checkpoint", str(checkpoint), "--sha256", digest, "--model-id", args.model_id,
        "--manifest", str(manifest), "--output-dir", str(output), "--device", "cuda:0",
        "--batch-size", str(batch_size), "--workers", str(args.workers),
    ]
    if formal:
        command += ["--expected-images", str(EXPECTED_IMAGES), "--expected-boxes", str(EXPECTED_BOXES)]
    else:
        # Probe manifests are intentionally smaller than the fixed validation
        # split. Mark them as bounded smoke/search evaluations so the evaluator
        # does not apply the 22,000-image formal-validation contract.
        command += ["--limit", str(args.probe_images)]
    started = time.monotonic()
    log_path = output.with_suffix(".log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT,
                       env=os.environ | {"PYTHONUNBUFFERED": "1"})
    metrics = json.loads((output / "metrics.json").read_text())
    if set(metrics) != set(FIELDS) or not all(math.isfinite(float(metrics[key])) for key in FIELDS):
        raise ValueError("incomplete or non-finite COCO metrics")
    if formal and (metrics["images"] != EXPECTED_IMAGES or metrics["ground_truth_boxes"] != EXPECTED_BOXES):
        raise ValueError("formal validation contract mismatch")
    names = ("metrics.json", "performance.json", "ground_truth.coco.json", "detections.coco.json",
             "physical_candidate_evaluation.json")
    write_json(record_path, {
        "model_id": args.model_id, "tag": tag, "formal": formal, "metrics": metrics,
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest,
        "manifest": str(manifest), "manifest_sha256": sha256(manifest),
        "quality_passed": metrics["AP50_95"] >= MIN_AP if formal else None,
        "seconds": time.monotonic() - started, "finished_at": now(),
        "files": {name: sha256(output / name) for name in names}, "command": command,
    })
    ensure_evaluation_link(output, canonical)
    print(json.dumps({"tag": tag, "formal": formal, "AP50_95": metrics["AP50_95"]}), flush=True)
    return metrics


def choose_spread(rows: list[dict], count: int, base_macs: int) -> list[dict]:
    rows = sorted(rows, key=lambda row: -row["macs"])
    if len(rows) < count:
        return rows
    chosen = [rows[0], rows[-1]]
    span = max((rows[0]["macs"] - rows[-1]["macs"]) / base_macs, 1e-6)
    ap_values = [row["probe"]["AP50_95"] for row in rows]
    ap_span = max(max(ap_values) - min(ap_values), 0.02)
    while len(chosen) < count:
        remaining = [row for row in rows if row not in chosen]
        def distance(row):
            return min(((row["macs"] - prior["macs"]) / base_macs / span) ** 2 +
                       ((row["probe"]["AP50_95"] - prior["probe"]["AP50_95"]) / ap_span) ** 2
                       for prior in chosen)
        chosen.append(max(remaining, key=distance))
    return sorted(chosen, key=lambda row: -row["macs"])


def prune_family(args) -> None:
    import torch
    from model_library.pruning.local import (
        RawDetector, assert_finite, estimate_capacity, macs, profile, prune_round,
        save_candidate, taylor_scores,
    )
    from model_library.tools.check_pruning_baselines import load_original

    record = next(row for row in originals(args.portfolio) if row["model_id"] == args.model_id)
    run = args.portfolio / "families" / args.model_id
    if args.scratch_root is None:
        (run / "candidates").mkdir(parents=True, exist_ok=True)
    else:
        scratch = args.scratch_root.resolve()
        scratch_candidates = scratch / "candidates" / args.model_id
        scratch_probes = scratch / "probes"
        scratch_candidates.mkdir(parents=True, exist_ok=True)
        scratch_probes.mkdir(parents=True, exist_ok=True)
        run.mkdir(parents=True, exist_ok=True)
        candidate_link = run / "candidates"
        if candidate_link.is_symlink():
            if candidate_link.resolve() != scratch_candidates:
                raise ValueError("candidate scratch symlink points to a different directory")
        elif candidate_link.exists():
            raise ValueError("candidate directory already exists and is not the requested scratch link")
        else:
            candidate_link.symlink_to(scratch_candidates, target_is_directory=True)
        probe_link = args.portfolio / "probes"
        if probe_link.is_symlink():
            if probe_link.resolve() != scratch_probes:
                raise ValueError("probe scratch symlink points to a different directory")
        elif probe_link.exists():
            raise ValueError("probe directory already exists and is not the requested scratch link")
        else:
            try:
                probe_link.symlink_to(scratch_probes, target_is_directory=True)
            except FileExistsError:
                if not probe_link.is_symlink() or probe_link.resolve() != scratch_probes:
                    raise
    status_path = run / "status.json"
    state = None
    if status_path.exists():
        prior = json.loads(status_path.read_text())
        if prior.get("status") == "complete":
            print(json.dumps(prior, ensure_ascii=False, indent=2))
            return
        if not args.resume:
            raise RuntimeError("an incomplete pruning run exists; inspect it, then use --resume")
        if prior.get("model_id") != args.model_id:
            raise ValueError("resume status belongs to a different model")
        if prior.get("source_sha256") not in (None, record["checkpoint_sha256"]):
            raise ValueError("resume source checkpoint differs")
        if prior.get("pool_size") not in (None, args.pool_size):
            raise ValueError("resume candidate pool size differs")
        state = prior
        state.pop("error", None)
        state.setdefault("schema_version", 2)
        state.setdefault("source_sha256", record["checkpoint_sha256"])
        state.setdefault("pool_size", args.pool_size)
        state.setdefault("candidates", [])
        state.setdefault("full_checks", {})
        state.update(status="running", resumed_at=now(), resume_count=int(state.get("resume_count", 0)) + 1)
    if state is None:
        state = {"schema_version": 2, "status": "running", "model_id": args.model_id,
                 "source_sha256": record["checkpoint_sha256"], "pool_size": args.pool_size,
                 "started_at": now(), "quality_threshold": {"AP50_95": MIN_AP},
                 "candidates": [], "full_checks": {}}
    write_json(status_path, state)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        completed = state.get("candidates", [])
        indices = [int(row["candidate"]) for row in completed]
        if indices != list(range(1, len(completed) + 1)):
            raise ValueError("resume candidates are not a contiguous prefix")
        if completed:
            last = completed[-1]
            path = args.portfolio / last["checkpoint"]
            if not path.is_file() or sha256(path) != last["checkpoint_sha256"]:
                raise ValueError("resume candidate checkpoint is missing or changed")
            if not args.model_id.endswith("_ssd"):
                from model_library.compat import register_legacy_checkpoint_modules
                register_legacy_checkpoint_modules(args.model_id)
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            if checkpoint.get("format") != "aldpm_physical_module_v1" or checkpoint.get("model_id") != args.model_id:
                raise ValueError("resume candidate checkpoint format differs")
            model = checkpoint["model"].float().to("cuda:0").eval()
            view = RawDetector(model, args.model_id).eval()
        else:
            model = load_original(args.portfolio, record, "cuda:0")
            view = RawDetector(model, args.model_id).eval()
        view.requires_grad_(True)
        example = torch.rand(1, 3, record["input_size"], record["input_size"], device="cuda:0")
        spatial, excluded = profile(view, example)
        if completed:
            base_macs = int(state["base_macs"])
            base_parameters = int(state["base_parameters"])
            pilot = state["capacity_pilot"]
            maximum = float(state["maximum_target_reduction"])
            targets = [float(value) for value in state["targets"]]
            expected_macs = int(completed[-1]["macs"])
            if macs(view, spatial, excluded) != expected_macs:
                raise ValueError("resume candidate structure differs from recorded MACs")
        else:
            base_macs = macs(view, spatial, excluded)
            base_parameters = sum(parameter.numel() for parameter in view.parameters())
            pilot = estimate_capacity(view, example)
            maximum = min(MAX_REDUCTIONS[args.model_id], pilot["feasible_reduction"] * 0.85)
            if maximum <= 0.02:
                raise ValueError("safe physical-pruning span is too small")
            targets = [maximum * index / args.pool_size for index in range(1, args.pool_size + 1)]
        score_records = [json.loads(line) for line in (args.portfolio / "manifests/score.jsonl").read_text().splitlines()]
        state.update(base_macs=base_macs, base_parameters=base_parameters, capacity_pilot=pilot,
                     maximum_target_reduction=maximum, targets=targets)
        write_json(status_path, state)
        history_path = run / "pruning_history.json"
        history = json.loads(history_path.read_text()).get("rounds", []) if history_path.exists() else []
        history = [row for row in history if int(row["candidate"]) <= len(completed)]
        write_json(history_path, {"rounds": history})
        for index, target in enumerate(targets[len(completed):], start=len(completed) + 1):
            target_macs = int(base_macs * (1 - target))
            rounds = 0
            while macs(view, spatial, excluded) > target_macs:
                current = macs(view, spatial, excluded)
                intermediate = max(target_macs, current - int(base_macs * 0.02))
                scores, losses = taylor_scores(view, score_records, "cuda:0", record["input_size"])
                operations = prune_round(view, example, scores, intermediate, spatial, excluded,
                                         target / maximum)
                history.append({"candidate": index, "round": rounds + 1, "target": target,
                                "task_losses": losses, "operations": operations})
                rounds += 1
                del scores
                write_json(run / "pruning_history.json", {"rounds": history})
            current_macs = macs(view, spatial, excluded)
            with torch.no_grad():
                assert_finite(view(example))
            path = run / "candidates" / f"c{index:02d}.pt"
            if path.exists():
                if not args.resume:
                    raise FileExistsError(path)
                preserved = quarantine(path, "orphan")
                print(json.dumps({"preserved_orphan_candidate": str(preserved)}), flush=True)
                orphan_probe = args.portfolio / "probes" / f"{args.model_id}__c{index:02d}"
                if orphan_probe.exists():
                    preserved_probe = quarantine(orphan_probe, "orphan")
                    print(json.dumps({"preserved_orphan_probe": str(preserved_probe)}), flush=True)
            metadata = {
                "model_id": args.model_id, "candidate": index, "class_names": CLASS_NAMES,
                "source_sha256": record["checkpoint_sha256"], "gradient_updates": 0,
                "bn_recalibration": False, "raw_only": True, "target_macs_reduction": target,
                "actual_macs_reduction": 1 - current_macs / base_macs,
            }
            saved = save_candidate(view, path, metadata, example)
            probe = run_evaluation(args, path, saved["checkpoint_sha256"],
                                   f"{args.model_id}__c{index:02d}", False, args.probe_batch)
            candidate = {
                **metadata, "checkpoint": str(path.relative_to(args.portfolio)),
                "checkpoint_sha256": saved["checkpoint_sha256"], "bytes": path.stat().st_size,
                "macs": current_macs, "parameters": sum(parameter.numel() for parameter in view.parameters()),
                "probe": probe, "save_reload_verified": saved["save_reload_verified"],
            }
            state["candidates"].append(candidate)
            state.update(phase="candidate_pool", completed_candidates=index, updated_at=now())
            write_json(status_path, state)
            print(json.dumps({"candidate": index, "reduction": candidate["actual_macs_reduction"],
                              "probe_AP50_95": probe["AP50_95"]}), flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        del view, model, example
        gc.collect()
        torch.cuda.empty_cache()

        # Probe is only a search signal. Formal acceptance always uses all 22,000 images.
        pool = [row for row in state["candidates"] if row["probe"]["AP50_95"] >= MIN_AP]
        if len(pool) < 9:
            raise RuntimeError("fewer than nine probe-qualified candidates; reduce the compression ceiling")
        while True:
            selected = choose_spread(pool, 9, base_macs)
            if len(selected) != 9:
                raise RuntimeError("cannot form nine distinct physical levels")
            failed = []

            def formal_check(row):
                key = str(row["candidate"])
                checkpoint = args.portfolio / row["checkpoint"]
                metrics = run_evaluation(args, checkpoint, row["checkpoint_sha256"],
                                         f"{args.model_id}__c{row['candidate']:02d}", True,
                                         args.formal_batch)
                return key, row, metrics

            formal_jobs = max(1, int(getattr(args, "formal_jobs", 1)))
            if formal_jobs == 1:
                completed_checks = (formal_check(row) for row in selected)
                iterator = completed_checks
            else:
                executor = ThreadPoolExecutor(max_workers=formal_jobs)
                futures = [executor.submit(formal_check, row) for row in selected]
                iterator = (future.result() for future in as_completed(futures))
            try:
                for key, row, metrics in iterator:
                    state["full_checks"][key] = {
                        "metrics": metrics,
                        "passed": metrics["AP50_95"] >= MIN_AP,
                    }
                    write_json(status_path, state)
                    if not state["full_checks"][key]["passed"]:
                        failed.append(row)
            finally:
                if formal_jobs != 1:
                    executor.shutdown(wait=True)
            if not failed:
                break
            deepest_failed_macs = max(row["macs"] for row in failed)
            pool = [row for row in pool if row["macs"] > deepest_failed_macs]
            if len(pool) < 9:
                raise RuntimeError("full validation left fewer than nine AP-qualified candidates")

        final = [{
            "model_id": args.model_id, "level": 0, "checkpoint": record["copy"],
            "checkpoint_sha256": record["checkpoint_sha256"], "bytes": record["bytes"],
            "macs": base_macs, "parameters": base_parameters, "actual_macs_reduction": 0.0,
            "metrics": record["metrics"], "validation": f"validation/{args.model_id}__p00",
            "kind": "original_byte_identical",
        }]
        for level, row in enumerate(selected, start=1):
            source = args.portfolio / row["checkpoint"]
            destination = args.portfolio / "models" / f"{args.model_id}__p{level:02d}__pruned.pt"
            link_or_copy(source, destination)
            source_validation = args.portfolio / "validation" / f"{args.model_id}__c{row['candidate']:02d}"
            target_validation = args.portfolio / "validation" / f"{args.model_id}__p{level:02d}"
            link_tree(source_validation, target_validation)
            metrics = state["full_checks"][str(row["candidate"])]["metrics"]
            final.append({
                **row, "level": level, "checkpoint": str(destination.relative_to(args.portfolio)),
                "validation": str(target_validation.relative_to(args.portfolio)), "metrics": metrics,
                "kind": "physical_raw_no_recovery", "gradient_updates": 0, "bn_recalibration": False,
            })
        if len(final) != 10 or final[-1]["metrics"]["AP50_95"] < MIN_AP:
            raise AssertionError("final ten-level AP quality contract failed")
        manifest = {
            "schema_version": 1, "dataset": "MIO-TCD Localization binary", "model_id": args.model_id,
            "status": "complete", "models": final, "actual_models": len(final),
            "quality_threshold": {"AP50_95": MIN_AP}, "selection_uses_validation_not_test": True,
            "gradient_updates": 0, "bn_recalibration": False, "finished_at": now(),
        }
        write_json(run / "final_manifest.json", manifest)
        state.update(status="complete", phase="finished", final_models=10, selected_candidates=[row["candidate"] for row in selected],
                     final_p09_AP50_95=final[-1]["metrics"]["AP50_95"],
                     scratch_cleanup={"status": "pending"},
                     finished_at=now())
        write_json(status_path, state)
        try:
            cleanup = scratch_cleanup(args, run)
        except Exception:
            cleanup = {"status": "failed", "error": traceback.format_exc(), "finished_at": now()}
            print(json.dumps({"scratch_cleanup_failed": cleanup["error"]}), flush=True)
        state["scratch_cleanup"] = cleanup
        write_json(status_path, state)
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    except Exception:
        state.update(status="failed", error=traceback.format_exc(), updated_at=now())
        write_json(status_path, state)
        raise


def smoke_family(args) -> None:
    """CPU-only checkpoint, two-class loss, backward, and raw-forward check."""
    import torch
    from model_library.pruning.local import RawDetector, assert_finite, detection_loss
    from model_library.tools.check_pruning_baselines import load_original

    record = next(row for row in originals(args.portfolio) if row["model_id"] == args.model_id)
    calibration = json.loads((args.portfolio / "manifests/score.jsonl").read_text().splitlines()[0])
    labels = calibration.get("labels", [1] * len(calibration["boxes"]))
    if len(set(labels)) < 2:
        # Prefer a record that exercises both foreground classes when available.
        for line in (args.portfolio / "manifests/score.jsonl").read_text().splitlines()[1:]:
            candidate = json.loads(line)
            candidate_labels = candidate.get("labels", [1] * len(candidate["boxes"]))
            if len(set(candidate_labels)) >= 2:
                calibration, labels = candidate, candidate_labels
                break
    model = load_original(args.portfolio, record, "cpu")
    model.requires_grad_(True)
    loss = detection_loss(model, args.model_id, calibration, "cpu", record["input_size"])
    if not torch.isfinite(loss):
        raise ValueError("non-finite two-class detection loss")
    loss.backward()
    gradients = sum(int(parameter.grad is not None and parameter.grad.abs().sum() > 0)
                    for parameter in model.parameters())
    if gradients == 0:
        raise ValueError("two-class detection loss produced no gradients")
    model.zero_grad(set_to_none=True)
    sample = torch.rand(1, 3, record["input_size"], record["input_size"])
    with torch.no_grad():
        assert_finite(RawDetector(model.eval(), args.model_id)(sample))
    print(json.dumps({
        "status": "smoke_passed", "model_id": args.model_id,
        "checkpoint_sha256": record["checkpoint_sha256"], "labels_exercised": sorted(set(labels)),
        "loss": float(loss.detach()), "parameters_with_gradient": gradients,
    }, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "smoke", "prune"))
    parser.add_argument("--model-id", required=True, choices=MODEL_IDS)
    parser.add_argument("--portfolio", type=Path, default=ROOT / "model_library/runtime/experiments/miotcd_pruning_20260901")
    parser.add_argument("--checkpoint")
    parser.add_argument("--baseline-validation")
    parser.add_argument("--train-manifest", type=Path,
                        default=ROOT / "datasets/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/train.jsonl")
    parser.add_argument("--val-manifest", type=Path,
                        default=ROOT / "datasets/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/val.jsonl")
    parser.add_argument("--score-images", type=int, default=16)
    parser.add_argument("--probe-images", type=int, default=1024)
    parser.add_argument("--pool-size", type=int, default=18)
    parser.add_argument("--probe-batch", type=int, default=32)
    parser.add_argument("--formal-batch", type=int, default=32)
    parser.add_argument("--formal-jobs", type=int, default=1,
                        help="number of distinct full-validation candidates to evaluate concurrently")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--scratch-root", type=Path)
    parser.add_argument("--resume", action="store_true",
                        help="explicitly resume a hash-checked incomplete run at a candidate boundary")
    args = parser.parse_args()
    if args.pool_size < 9:
        parser.error("candidate pool must contain at least nine levels")
    if not 1 <= args.formal_jobs <= 8:
        parser.error("formal jobs must be between 1 and 8")
    if args.mode == "prepare":
        prepare_family(args)
    elif args.mode == "smoke":
        smoke_family(args)
    else:
        prune_family(args)


if __name__ == "__main__":
    main()
