#!/usr/bin/env python3
"""Assemble five completed MIO-TCD P00-P09 families into one verified archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

ROOT = Path(__file__).resolve().parents[3]
FAMILY_ORDER = (
    "vgg19_ssd", "resnet50_ssd", "yolo26_native", "yolo26_mnv4", "yolo26_effv2s",
)
DISPLAY_NAMES = {
    "vgg19_ssd": "VGG19 + SSD",
    "resnet50_ssd": "ResNet50 + SSD",
    "yolo26_native": "YOLO26 Native",
    "yolo26_mnv4": "MobileNetV4 + YOLO26",
    "yolo26_effv2s": "EfficientNetV2-S + YOLO26",
}
FIELDS = (
    "AP50", "AP50_95", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large",
    "images", "ground_truth_boxes", "detections",
)
EXPECTED_IMAGES = 22000
EXPECTED_BOXES = 67647
MIN_AP = 0.20
PIPELINE_SOURCES = (
    "model_library/sourcecode/pruning/local.py",
    "model_library/sourcecode/tools/evaluate_pruned_candidate.py",
    "model_library/sourcecode/tools/run_miotcd_pruning.py",
    "model_library/sourcecode/tools/assemble_miotcd_pruning.py",
    "model_library/sourcecode/tools/verify_miotcd_pruning_archive.py",
    "model_library/sourcecode/tools/watch_miotcd_training_completion.py",
    "tools/run_miotcd_pruning_queue.sh",
    "tools/run_miotcd_pruning_finalize_queue.sh",
)
CONFIG_SOURCES = tuple(
    f"model_library/runtime/configs/miotcd_binary/v{index}_{model_id}.yaml"
    for index, model_id in enumerate(FAMILY_ORDER, start=1)
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def metric(value) -> str:
    return str(value) if isinstance(value, int) else f"{float(value):.10g}"


def validate_family(portfolio: Path, model_id: str) -> dict:
    path = portfolio / "families" / model_id / "final_manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing completed family manifest: {path}")
    manifest = json.loads(path.read_text())
    rows = manifest.get("models", [])
    if manifest.get("status") != "complete" or len(rows) != 10:
        raise ValueError(f"{model_id} is not a complete ten-level family")
    if [int(row["level"]) for row in rows] != list(range(10)):
        raise ValueError(f"{model_id} levels are not exactly P00-P09")
    previous_macs = None
    for row in rows:
        metrics = row.get("metrics", {})
        if any(field not in metrics for field in FIELDS):
            raise ValueError(f"{model_id} P{row['level']:02d} has incomplete metrics")
        if metrics["images"] != EXPECTED_IMAGES or metrics["ground_truth_boxes"] != EXPECTED_BOXES:
            raise ValueError(f"{model_id} P{row['level']:02d} validation contract differs")
        if float(metrics["AP50_95"]) < MIN_AP:
            raise ValueError(f"{model_id} P{row['level']:02d} AP50:95 is below {MIN_AP}")
        checkpoint = portfolio / row["checkpoint"]
        if not checkpoint.is_file() or sha256(checkpoint) != row["checkpoint_sha256"]:
            raise ValueError(f"{model_id} P{row['level']:02d} checkpoint hash differs")
        if previous_macs is not None and int(row["macs"]) > previous_macs:
            raise ValueError(f"{model_id} pruned MACs are not non-increasing")
        previous_macs = int(row["macs"])
        validation = portfolio / row["validation"]
        for name in ("metrics.json", "performance.json", "ground_truth.coco.json", "detections.coco.json"):
            if not (validation / name).is_file():
                raise FileNotFoundError(validation / name)
        if json.loads((validation / "metrics.json").read_text()) != metrics:
            raise ValueError(f"{model_id} P{row['level']:02d} metrics evidence differs")
    if float(rows[-1]["metrics"]["AP50_95"]) < MIN_AP:
        raise AssertionError(f"{model_id} P09 quality gate failed")
    return manifest


def archive_provenance(portfolio: Path, staging: Path) -> dict:
    copied = {}
    for relative in PIPELINE_SOURCES + CONFIG_SOURCES:
        source = ROOT / relative
        if not source.is_file():
            raise FileNotFoundError(f"missing pipeline provenance source: {source}")
        destination = staging / "provenance/repository" / relative
        link_or_copy(source, destination)
        copied[str(destination.relative_to(staging))] = sha256(destination)
    portfolio_sources = {
        "originals_manifest.json": portfolio / "originals_manifest.json",
        "manifests/data_verified.json": portfolio / "manifests/data_verified.json",
        "manifests/subsets.json": portfolio / "manifests/subsets.json",
    }
    for model_id in FAMILY_ORDER:
        for name in ("final_manifest.json", "status.json", "pruning_history.json"):
            portfolio_sources[f"families/{model_id}/{name}"] = portfolio / "families" / model_id / name
    for relative, source in portfolio_sources.items():
        if not source.is_file():
            raise FileNotFoundError(f"missing completed pruning provenance: {source}")
        destination = staging / "provenance/portfolio" / relative
        link_or_copy(source, destination)
        copied[str(destination.relative_to(staging))] = sha256(destination)
    return {"files": copied, "pipeline_sources": list(PIPELINE_SOURCES),
            "experiment_configs": list(CONFIG_SOURCES)}


def assemble(portfolio: Path, output: Path) -> dict:
    portfolio, output = portfolio.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to replace existing archive: {output}")
    families = {model_id: validate_family(portfolio, model_id) for model_id in FAMILY_ORDER}
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent))
    inventory = []
    try:
        for model_id in FAMILY_ORDER:
            for row in families[model_id]["models"]:
                level = int(row["level"])
                source_checkpoint = portfolio / row["checkpoint"]
                suffix = "original" if level == 0 else "pruned"
                checkpoint_name = f"{model_id}__p{level:02d}__{suffix}.pt"
                destination_checkpoint = staging / "models" / checkpoint_name
                link_or_copy(source_checkpoint, destination_checkpoint)
                if sha256(destination_checkpoint) != row["checkpoint_sha256"]:
                    raise ValueError(f"archive copy hash mismatch: {checkpoint_name}")

                source_validation = portfolio / row["validation"]
                destination_validation = staging / "validation" / f"{model_id}__p{level:02d}"
                destination_validation.mkdir(parents=True)
                evidence = {}
                for source in sorted(source_validation.iterdir()):
                    if source.is_file() and source.name != "record.json":
                        destination = destination_validation / source.name
                        link_or_copy(source, destination)
                        evidence[source.name] = sha256(destination)
                archived = {
                    "schema_version": 1, "dataset": "MIO-TCD Localization binary",
                    "model_id": model_id, "level": level, "kind": row["kind"],
                    "checkpoint": f"models/{checkpoint_name}",
                    "checkpoint_sha256": row["checkpoint_sha256"],
                    "bytes": destination_checkpoint.stat().st_size,
                    "parameters": int(row["parameters"]), "macs": int(row["macs"]),
                    "actual_macs_reduction": float(row.get("actual_macs_reduction", 0.0)),
                    "metrics": row["metrics"], "quality_passed": float(row["metrics"]["AP50_95"]) >= MIN_AP,
                    "validation_contract": {"images": EXPECTED_IMAGES, "ground_truth_boxes": EXPECTED_BOXES},
                    "validation_files": evidence,
                    "selection_uses_validation_not_test": True,
                }
                write_json(destination_validation / "record.json", archived)
                inventory.append(archived)

        if len(inventory) != 50:
            raise AssertionError("archive does not contain exactly five ten-level families")
        data_proof = portfolio / "manifests" / "data_verified.json"
        link_or_copy(data_proof, staging / "data_verified.json")
        provenance = archive_provenance(portfolio, staging)
        manifest = {
            "schema_version": 1, "archive": output.name,
            "dataset": "MIO-TCD Localization car vs other motor vehicle",
            "classes": ["car", "other_motor_vehicle"], "official_test_used": False,
            "families": list(FAMILY_ORDER), "models": inventory,
            "model_count": len(inventory), "quality_threshold": {"AP50_95": MIN_AP},
            "validation_contract": {"images": EXPECTED_IMAGES, "ground_truth_boxes": EXPECTED_BOXES},
            "provenance": provenance,
            "files": {}, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }

        lines = [
            "# MIO-TCD 五组模型剪枝归档", "",
            "每组 P00-P09 共 10 档；P00 为原始权重副本，P01-P09 为任务损失 Taylor 结构化物理剪枝模型。",
            "全部档位均使用固定 22,000 张 validation、67,647 个 GT 的共享 COCO evaluator 完整验证；官方 test 未使用。",
            f"归档门槛为每档 AP50:95 ≥ {MIN_AP:.2f}，五组最终 P09 均通过。", "",
            "执行源码、五组配置、候选选择状态及剪枝历史保存在 `provenance/`，并纳入 manifest SHA-256 清单。", "",
        ]
        header = ("| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | "
                  "AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | "
                  "ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 完整记录 |")
        separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
        for model_id in FAMILY_ORDER:
            lines += [f"## {DISPLAY_NAMES[model_id]}", "", header, separator]
            for row in (item for item in inventory if item["model_id"] == model_id):
                level = row["level"]
                metrics = row["metrics"]
                checkpoint = row["checkpoint"]
                record = f"validation/{model_id}__p{level:02d}/record.json"
                values = [metric(metrics[field]) for field in FIELDS]
                lines.append(
                    f"| [{DISPLAY_NAMES[model_id]} P{level:02d}]({checkpoint}) | " +
                    " | ".join(values) +
                    f" | {row['parameters']:,} | {row['macs'] / 1e9:.6f} | "
                    f"{row['actual_macs_reduction']:.2%} | [JSON]({record}) |"
                )
            lines.append("")
        (staging / "README.md").write_text("\n".join(lines))

        model_index = [
            "# 当前 50 份 MIO-TCD 模型权重", "",
            "每组 P00-P09 共 10 档；P00 为原始权重，P01-P09 为结构化物理剪枝模型。", "",
            "| 模型 | P00 | P01 | P02 | P03 | P04 | P05 | P06 | P07 | P08 | P09 |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for model_id in FAMILY_ORDER:
            links = []
            for level in range(10):
                suffix = "original" if level == 0 else "pruned"
                name = f"{model_id}__p{level:02d}__{suffix}.pt"
                links.append(f"[P{level:02d}]({name})")
            model_index.append(f"| {DISPLAY_NAMES[model_id]} | " + " | ".join(links) + " |")
        model_index += [
            "", "[完整实验数据](../README.md) · [SHA-256 清单](../manifest.json)", "",
            "所有权重在归档前均已逐文件校验；完整模型加载和前向验证结果由交付流程另存为验证报告。", "",
        ]
        (staging / "models" / "README.md").write_text("\n".join(model_index))

        write_json(staging / "unification_verification.json", {
            "schema_version": 1,
            "dataset": "MIO-TCD Localization binary",
            "models": 50,
            "families": 5,
            "levels_per_family": 10,
            "validation_records": 50,
            "all_weight_and_evidence_hashes_verified": True,
            "strict_macs_decrease_per_family": all(
                all(int(rows[index]["macs"]) < int(rows[index - 1]["macs"])
                    for index in range(1, len(rows)))
                for rows in (families[model_id]["models"] for model_id in FAMILY_ORDER)
            ),
            "macs_nonincreasing_per_family": True,
            "all_AP50_95_at_least_0_20": True,
            "full_checkpoint_forward_verification": "recorded_by_external_delivery_verifier",
        })
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                manifest["files"][str(path.relative_to(staging))] = {
                    "bytes": path.stat().st_size, "sha256": sha256(path),
                }
        write_json(staging / "manifest.json", manifest)
        staging.replace(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return {"status": "complete", "output": str(output), "families": 5, "models": 50,
            "p09_AP50_95": {model_id: families[model_id]["models"][-1]["metrics"]["AP50_95"]
                              for model_id in FAMILY_ORDER}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path,
                        default=ROOT / "model_library/runtime/experiments/miotcd_pruning_20260901")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "model_library/miotcd_pruning_models_final_20260901")
    args = parser.parse_args()
    print(json.dumps(assemble(args.portfolio, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
