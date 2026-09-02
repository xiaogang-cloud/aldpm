#!/usr/bin/env python3
"""Update the MIO-TCD experiment record from a verified five-family archive."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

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
METRIC_FIELDS = (
    "AP50", "AP50_95", "AP75", "AP_small", "AP_medium", "AP_large",
    "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large",
    "images", "ground_truth_boxes", "detections",
)
BEGIN = "<!-- MIO-TCD-PRUNING:BEGIN -->"
END = "<!-- MIO-TCD-PRUNING:END -->"


def metric(value) -> str:
    return str(value) if isinstance(value, int) else f"{float(value):.10f}"


def load_verified_archive(archive: Path, verification: Path,
                          forward_verification: Path | None = None) -> tuple[dict, dict[str, list[dict]]]:
    manifest_path = archive / "manifest.json"
    if not manifest_path.is_file() or not verification.is_file():
        raise FileNotFoundError("archive manifest and independent verification report are required")
    manifest = json.loads(manifest_path.read_text())
    report = json.loads(verification.read_text())
    if report.get("status") != "verified" or int(report.get("models", -1)) != 50:
        raise ValueError("local archive verification has not passed for all 50 models")
    if Path(report.get("archive", "")).resolve() != archive.resolve():
        raise ValueError("local verification report belongs to a different archive")
    from model_library.sourcecode.tools.verify_miotcd_pruning_archive import sha256
    manifest_digest = sha256(manifest_path)
    if report.get("manifest_sha256") != manifest_digest:
        raise ValueError("local verification report belongs to a different manifest revision")
    proof = report
    if not report.get("full_checkpoint_forward_verification"):
        if forward_verification is None or not forward_verification.is_file():
            raise ValueError("a full 50-checkpoint forward-verification report is required")
        proof = json.loads(forward_verification.read_text())
        if (proof.get("status") != "verified" or int(proof.get("models", -1)) != 50 or
                proof.get("manifest_sha256") != manifest_digest):
            raise ValueError("forward-verification report belongs to a different archive manifest")
    if not proof.get("full_checkpoint_forward_verification"):
        raise ValueError("all 50 checkpoints require load-and-forward verification before documentation")
    checks = proof.get("checks", [])
    expected_checks = {(model_id, level) for model_id in FAMILY_ORDER for level in range(10)}
    observed_checks = {(row.get("model_id"), int(row.get("level", -1))) for row in checks}
    if (len(checks) != 50 or observed_checks != expected_checks or
            not all(row.get("forward_verified") and row.get("metrics_verified") for row in checks)):
        raise ValueError("forward-verification report does not prove all 50 checkpoints")
    if manifest.get("model_count") != 50 or tuple(manifest.get("families", ())) != FAMILY_ORDER:
        raise ValueError("archive is not the expected five-family, 50-model delivery")
    grouped = {model_id: [] for model_id in FAMILY_ORDER}
    for row in manifest.get("models", []):
        if row.get("model_id") not in grouped:
            raise ValueError(f"unexpected model family: {row.get('model_id')}")
        if any(field not in row.get("metrics", {}) for field in METRIC_FIELDS):
            raise ValueError("archive record has incomplete COCO metrics")
        grouped[row["model_id"]].append(row)
    for model_id, rows in grouped.items():
        rows.sort(key=lambda row: int(row["level"]))
        if [int(row["level"]) for row in rows] != list(range(10)):
            raise ValueError(f"{model_id} is not exactly P00-P09")
        if any(float(row["metrics"]["AP50_95"]) < 0.20 for row in rows):
            raise ValueError(f"{model_id} contains an AP50:95 result below 0.20")
    return manifest, grouped


def archive_link(document: Path, archive: Path, relative: str) -> str:
    # Markdown links are resolved from the document directory.  Computing the
    # path relative to the repository's parent duplicated the repository name
    # for the real ``docs/`` layout (``../aldpm/model_library/...``).
    return Path(os.path.relpath(archive / relative, start=document.parent))


def summary_section(document: Path, archive: Path, grouped: dict[str, list[dict]]) -> str:
    header = ("| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | "
              "AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | "
              "ground_truth_boxes | detections | 完整结果 |")
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    lines = ["## 2. 完整 COCO validation 总表", "", header, separator]
    for model_id in FAMILY_ORDER:
        row = grouped[model_id][0]
        values = [metric(row["metrics"][field]) for field in METRIC_FIELDS]
        checkpoint = archive_link(document, archive, row["checkpoint"])
        record = archive_link(document, archive, f"validation/{model_id}__p00/record.json")
        lines.append(
            f"| [{DISPLAY_NAMES[model_id]} best.pt / P00]({checkpoint.as_posix()}) | "
            + " | ".join(values) + f" | [JSON]({record.as_posix()}) |"
        )
    lines += ["", "以上五组均来自固定 22,000 张 validation 的完整共享 COCO evaluator；训练期内部 mAP 与官方 test 均未用于本表。", ""]
    return "\n".join(lines)


def completed_models_section(document: Path, archive: Path, grouped: dict[str, list[dict]]) -> str:
    lines = ["## 6. MobileNetV4 与 EfficientNetV2-S", "",
             "两组训练完成后均使用训练器选出的 `best.pt` 执行固定 MIO-TCD validation，完整结果如下：", "",
             "| 模型 | AP50 | AP50:95 | AP75 | detections | 完整记录 |",
             "|---|---:|---:|---:|---:|---|"]
    for model_id in ("yolo26_mnv4", "yolo26_effv2s"):
        row = grouped[model_id][0]
        metrics = row["metrics"]
        record = archive_link(document, archive, f"validation/{model_id}__p00/record.json")
        lines.append(
            f"| {DISPLAY_NAMES[model_id]} | {metric(metrics['AP50'])} | {metric(metrics['AP50_95'])} | "
            f"{metric(metrics['AP75'])} | {metrics['detections']} | [JSON]({record.as_posix()}) |"
        )
    lines += ["", "两组的 P00 原始权重与 P01-P09 剪枝权重均进入下方统一归档。", ""]
    return "\n".join(lines)


def pruning_block(document: Path, archive: Path, grouped: dict[str, list[dict]]) -> str:
    header = ("| 模型/权重 | AP50 | AP50:95 | AP75 | AP_small | AP_medium | AP_large | "
              "AR_max1 | AR_max10 | AR_max100 | AR_small | AR_medium | AR_large | images | "
              "ground_truth_boxes | detections | 参数量 | GMAC | MAC降幅 | 完整记录 |")
    separator = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    lines = [BEGIN, "## 8. 五组 P00-P09 物理剪枝完整归档", "",
             "每组共 10 档：P00 为字节一致的原始权重副本，P01-P09 为任务损失 Taylor 结构化物理剪枝权重。",
             "全部 50 档均完成固定 validation；每档 AP50:95 均不低于 0.20，且每组 P01-P09 的 MAC 严格递减。", ""]
    for model_id in FAMILY_ORDER:
        lines += [f"### {DISPLAY_NAMES[model_id]}", "", header, separator]
        for row in grouped[model_id]:
            metrics = row["metrics"]
            values = [metric(metrics[field]) for field in METRIC_FIELDS]
            checkpoint = archive_link(document, archive, row["checkpoint"])
            record = archive_link(document, archive, f"validation/{model_id}__p{int(row['level']):02d}/record.json")
            lines.append(
                f"| [{DISPLAY_NAMES[model_id]} P{int(row['level']):02d}]({checkpoint.as_posix()}) | "
                + " | ".join(values)
                + f" | {int(row['parameters']):,} | {int(row['macs']) / 1e9:.6f} | "
                  f"{float(row.get('actual_macs_reduction', 0)):.2%} | [JSON]({record.as_posix()}) |"
            )
        lines.append("")
    manifest_link = archive_link(document, archive, "manifest.json")
    lines += [f"归档清单与 SHA-256：[manifest.json]({manifest_link.as_posix()})。", END, ""]
    return "\n".join(lines)


def replace_section(text: str, number: int, replacement: str) -> str:
    start_token = f"## {number}. "
    next_token = f"## {number + 1}. "
    start = text.find(start_token)
    end = text.find(next_token, start + len(start_token))
    if start < 0 or end < 0:
        raise ValueError(f"document is missing section {number} boundaries")
    return text[:start] + replacement.rstrip() + "\n\n" + text[end:]


def update_document(document: Path, archive: Path, verification: Path,
                    forward_verification: Path | None = None) -> None:
    _, grouped = load_verified_archive(archive, verification, forward_verification)
    text = document.read_text()
    text = replace_section(text, 2, summary_section(document, archive, grouped))
    text = replace_section(text, 6, completed_models_section(document, archive, grouped))
    block = pruning_block(document, archive, grouped)
    if BEGIN in text or END in text:
        if text.count(BEGIN) != 1 or text.count(END) != 1:
            raise ValueError("document has inconsistent pruning block markers")
        start, end = text.index(BEGIN), text.index(END) + len(END)
        text = text[:start] + block.rstrip() + text[end:]
    else:
        text = text.rstrip() + "\n\n" + block
    temporary = document.with_suffix(document.suffix + ".tmp")
    temporary.write_text(text.rstrip() + "\n")
    temporary.replace(document)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument("--forward-verification", type=Path,
                        help="remote full load/forward report for the same manifest when local verification is hash-only")
    parser.add_argument("--document", type=Path, default=ROOT / "docs/实验数据-MIO-TCD.md")
    args = parser.parse_args()
    forward = args.forward_verification.resolve() if args.forward_verification else None
    update_document(args.document.resolve(), args.archive.resolve(), args.verification.resolve(), forward)
    print(json.dumps({"status": "updated", "document": str(args.document.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
