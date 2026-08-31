#!/usr/bin/env python3
"""Prepare an isolated portfolio with verified independent baseline copies.

This does not prune, convert precision, or claim deployment readiness. Original
checkpoints and their manifests are read-only inputs. Safe to rerun: existing
copies must match exactly; no existing checkpoint is ever overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

ROOT = Path(__file__).resolve().parents[3]
LIBRARY = ROOT / "model_library"
DEFAULT_OUTPUT = LIBRARY / "runtime/experiments/new_pruning_run"
MODEL_DIRS = (
    "v1_vgg19_ssd", "v2_resnet50_ssd", "v3_yolo26_native",
    "v4_yolo26_mnv4", "v5_yolo26_effv2s",
)
TARGETS = (0, .10, .20, .30, .40, .50, .60, .70, .80, .85)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def independent_copy(source: Path, destination: Path, expected: str) -> None:
    if sha256(source) != expected:
        raise ValueError(f"Source SHA-256 mismatch: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink():
        raise ValueError(f"Portfolio copies must not be symlinks: {destination}")
    if destination.exists():
        if os.path.samefile(source, destination):
            raise ValueError(f"Portfolio copies must not share the original inode: {destination}")
        if sha256(destination) != expected:
            raise ValueError(f"Existing copy changed; refusing overwrite: {destination}")
        return
    # Publish without replacing an existing file, including concurrent writers.
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".partial", delete=False) as f:
        temporary = Path(f.name)
    try:
        shutil.copyfile(source, temporary)
        if sha256(temporary) != expected:
            raise ValueError(f"Copy SHA-256 mismatch: {temporary}")
        os.link(temporary, destination)  # Link only the NEW temporary copy, never the source.
    finally:
        temporary.unlink(missing_ok=True)
    if sha256(source) != expected or os.path.samefile(source, destination):
        raise ValueError(f"Original preservation check failed: {source}")


def write_once(path: Path, payload: dict) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if path.exists():
        if json.loads(path.read_text()) != payload:
            raise ValueError(f"Metadata differs; refusing overwrite: {path}")
        return
    with path.open("x") as stream:
        stream.write(text)


def prepare(output: Path) -> dict:
    output = output.resolve()
    if output == LIBRARY or LIBRARY not in output.parents:
        raise ValueError("Portfolio must be a new directory inside model_library")
    for name in MODEL_DIRS:
        protected = (LIBRARY / "runtime/models" / name).resolve()
        if output == protected or protected in output.parents:
            raise ValueError("Cannot write a portfolio inside an original model directory")
    output.mkdir(parents=True, exist_ok=True)
    baseline_records, candidates = [], []
    for folder in MODEL_DIRS:
        directory = LIBRARY / "runtime/models" / folder
        original_manifest = directory / "manifest.json"
        manifest = json.loads(original_manifest.read_text())
        source = directory / "weights/original.pt"
        model_id = manifest["model_id"]
        target = output / "models" / f"{model_id}__p00__original.pt"
        expected = manifest["checkpoint_sha256"]
        independent_copy(source, target, expected)
        record = {
            "model_id": model_id,
            "source": str(source.relative_to(ROOT)),
            "source_manifest_sha256": sha256(original_manifest),
            "copy": str(target.relative_to(output)),
            "checkpoint_sha256": expected,
            "bytes": target.stat().st_size,
            "independent_inode": not os.path.samefile(source, target),
            "input_size": manifest["input_size"],
            "archived_validation_metrics": manifest["metrics"],
            "archived_metrics_are_not_tensorrt_results": True,
        }
        baseline_records.append(record)
        for index, reduction in enumerate(TARGETS):
            for precision in ("fp32", "fp16"):
                candidates.append({
                    "candidate_id": f"{model_id}__p{index:02d}__{precision}__r1",
                    "model_id": model_id,
                    "structural_level": index,
                    "exploration_target_flops_reduction": reduction,
                    "precision": precision,
                    "status": "planned_not_generated",
                    "checkpoint": None,
                    "engine": None,
                    "metrics": None,
                })
    write_once(output / "originals_manifest.json", {"schema_version": 1, "models": baseline_records})
    write_once(output / "planned_candidates.json", {
        "schema_version": 1,
        "description": "Plan only, NOT a runtime catalog. Targets may change after pilot.",
        "candidates": candidates,
    })
    return {"original_copies": len(baseline_records), "planned_candidates": len(candidates), "output": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
