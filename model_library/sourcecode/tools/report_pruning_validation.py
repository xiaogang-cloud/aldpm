#!/usr/bin/env python3
"""Render separate family/weight records; only verified full-val results count."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.tools.prepare_pruning_portfolio import DEFAULT_OUTPUT, sha256
from model_library.runtime import VAL_CONTRACT

METRICS = ("AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
           "AR_max1", "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large")
COUNT_METRICS = ("images", "ground_truth_boxes", "detections")


def verified_results(status, evidence_root, inventory):
    """Reject mismatched weights, incomplete splits, and altered result artifacts."""
    if status.get("validation_contract") != VAL_CONTRACT:
        raise ValueError("validation contract mismatch")
    if status.get("inventory_sha256") != sha256(inventory):
        raise ValueError("inventory hash mismatch")
    rows = {}
    for row in status["results"]:
        key = (row["model_id"], row["level"])
        if key in rows:
            raise ValueError(f"duplicate result: {key}")
        rows[key] = row
        if row["status"] != "complete":
            continue
        folder = evidence_root / f"{key[0]}__p{key[1]:02d}"
        for name in ("metrics.json", "ground_truth.coco.json", "detections.coco.json"):
            if sha256(folder / name) != row["evidence"][name]:
                raise ValueError(f"evidence changed: {folder / name}")
        metrics = json.loads((folder / "metrics.json").read_text())
        if metrics != row["metrics"]:
            raise ValueError("status metrics disagree with evidence")
        if any(metrics[k] != VAL_CONTRACT[k] for k in ("images", "ground_truth_boxes")):
            raise ValueError("partial validation cannot enter formal records")
        if any(not math.isfinite(metrics[k]) for k in METRICS):
            raise ValueError("non-finite metric")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    inventory_path = args.portfolio / "candidate_inventory.json"
    inventory = json.loads(inventory_path.read_text())
    status = json.loads((args.evidence_root / "status.json").read_text()) if args.evidence_root else {}
    results = verified_results(status, args.evidence_root, inventory_path) if status else {}
    models = inventory["models"]
    if len(models) != 50 or len({(m['model_id'], m['level']) for m in models}) != 50:
        raise ValueError("expected 50 unique candidates")
    for family in inventory["families"]:
        if sorted(m["level"] for m in models if m["model_id"] == family["model_id"]) != list(range(10)):
            raise ValueError("every family needs levels 0 through 9")
    for model in models:
        row = results.get((model["model_id"], model["level"]))
        if row and row["checkpoint_sha256"] != model["checkpoint_sha256"]:
            raise ValueError("result belongs to a different checkpoint")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "models").mkdir(exist_ok=True)
    completed = sum(r["status"] == "complete" for r in results.values())
    common = (
        "本轮只验证已有权重；P00 为原始模型副本，P01–P09 为未经恢复训练的物理结构剪枝模型。"
        "原始 original 文件不修改。本轮不代表 TensorRT FP16/FP32 引擎实验。\n\n"
        f"固定 UA-DETRAC val：{VAL_CONTRACT['images']:,} 张图、{VAL_CONTRACT['ground_truth_boxes']:,} 个 GT；"
        "不使用 test。SSD 输入 416，YOLO 输入 640；score=0.001，SSD NMS IoU=0.5，"
        "ignored IoA=0.5，COCO IoU=0.50:0.95，maxDets=100。\n\n"
        "指标按 0–1 原值填写；待验证不等于 0，也不引用历史原始模型 AP 代替本轮实测。"
        "MAC 为 batch=1 的 Conv/Linear/attention matmul 统计；不含 BN、逐元素操作、池化、解码和 NMS。"
        "验证总耗时包含数据读取、推理及 COCO 计算，不作为部署延迟。\n"
    )
    index = ["# 5090 剪枝模型实验记录\n", f"本轮完整验证已确认：**{completed}/50**。\n", common,
             "| 模型族 | 完成数 | 分表 |\n|---|---:|---|"]
    for family in inventory["families"]:
        model_id = family["model_id"]
        selected = sorted((m for m in models if m["model_id"] == model_id), key=lambda m: m["level"])
        count = sum(results.get((model_id, m["level"]), {}).get("status") == "complete" for m in selected)
        index.append(f"| {model_id} | {count}/10 | [实验表]({model_id}.md) |")
        lines = [f"# {model_id} — 5090 验证记录\n", common,
                 "| 档位 | 参数量 | GMAC | MAC 降幅 | AP50:95 | AP50 | AR100 | 状态 |\n|---|---:|---:|---:|---:|---:|---:|---|"]
        full_rows = []
        for model in selected:
            level = model["level"]
            name = f"{model_id}__p{level:02d}"
            result = results.get((model_id, level), {})
            done = result.get("status") == "complete"
            metrics = result["metrics"] if done else {}
            state = "完成" if done else result.get("status", "待验证")
            reduction = 1 - model["macs"] / family["baseline_macs"]
            values = [f"{metrics[k]:.6f}" if done else "—" for k in ("AP50_95", "AP50", "AR_max100")]
            full_rows.append((name, level, done, metrics, state))
            lines.append(f"| [P{level:02d}](models/{name}.md) | {model['parameters']:,} | {model['macs']/1e9:.4f} | "
                         f"{reduction:.2%} | {' | '.join(values)} | {state} |")
            checkpoint = os.path.relpath(args.portfolio / model["checkpoint"], args.output_dir / "models")
            card = [f"# {name} 实验记录\n", f"状态：**{state}**。\n", common,
                    f"权重：[文件]({checkpoint})\n\nSHA-256：`{model['checkpoint_sha256']}`\n",
                    f"参数量：{model['parameters']:,}；GMAC：{model['macs']/1e9:.6f}；MAC 降幅：{reduction:.4%}。\n",
                    "| 指标 | 本轮实测 |\n|---|---:|"]
            for key in METRICS:
                value = f"{metrics[key]:.8f}" if done else "待验证"
                card.append(f"| {key} | {value} |")
            for key in COUNT_METRICS:
                card.append(f"| {key} | {metrics[key] if done else '待验证'} |")
            if done:
                evidence = os.path.relpath(args.evidence_root / name, args.output_dir / "models")
                card += [f"\n图像数：{metrics['images']}；GT 数：{metrics['ground_truth_boxes']}；检测数：{metrics['detections']}。",
                         f"\nGPU：{status.get('gpu')}；PyTorch：{status.get('torch')}；CUDA：{status.get('cuda_runtime')}。",
                         f"\nBatch：{result.get('batch_size', 1)}；读图 workers：{result.get('workers', 0)}；"
                         f"cuDNN TF32：{result.get('allow_tf32', '旧运行默认配置')}。",
                         f"\n开始：{result['started_at']}；结束：{result.get('finished_at', '未记录')}；"
                         f"总耗时：{result.get('wall_seconds', '未记录')} 秒。",
                         f"\n证据：[metrics]({evidence}/metrics.json)、[GT]({evidence}/ground_truth.coco.json)、"
                         f"[detections]({evidence}/detections.coco.json)。",
                         "\n执行命令：\n\n```text\n" + " ".join(result["command"]) + "\n```"]
            (args.output_dir / "models" / f"{name}.md").write_text("\n".join(card) + "\n")
        lines += ["\n## 完整 COCO 指标\n",
                  "下列各表合计覆盖原始 metrics.json 的全部 15 个字段；AP/AR 为 0–1 原值，未验证不填 0。\n"]
        for title, keys in (("AP（6 项）", METRICS[:6]), ("AR（6 项）", METRICS[6:]),
                            ("验证样本与检测统计（3 项）", COUNT_METRICS)):
            lines += [f"\n### {title}\n", "| 档位 | " + " | ".join(keys) + " | 状态 |",
                      "|---|" + "---:|" * len(keys) + "---|"]
            for name, level, done, metrics, state in full_rows:
                values = [(str(metrics[k]) if k in COUNT_METRICS else f"{metrics[k]:.8f}") if done else "待验证" for k in keys]
                lines.append(f"| [P{level:02d}](models/{name}.md) | " + " | ".join(values) + f" | {state} |")
        (args.output_dir / f"{model_id}.md").write_text("\n".join(lines) + "\n")
    (args.output_dir / "README.md").write_text("\n".join(index) + "\n")
    print(json.dumps({"completed": completed, "candidates": len(models), "records": str(args.output_dir)}))


if __name__ == "__main__":
    main()
