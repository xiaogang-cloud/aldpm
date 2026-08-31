#!/usr/bin/env python3
"""Validate all selected physical artifacts and publish a non-deployment inventory."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.tools.prepare_pruning_portfolio import DEFAULT_OUTPUT, sha256
from model_library.runtime import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run-id", default="local_r1")
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    originals = json.loads((args.portfolio / "originals_manifest.json").read_text())["models"]
    baselines = json.loads((args.portfolio / "baseline_smoke_cpu.json").read_text())["checks"]
    baselines = {r["model_id"]: r for r in baselines}
    inventory, families = [], []
    for original in originals:
        model_id = original["model_id"]
        source, copied = resolve(original["source"]), args.portfolio / original["copy"]
        if copied.samefile(source):
            raise ValueError("Original and copied checkpoint must have independent inodes")
        for path in (source, copied):
            if sha256(path) != original["checkpoint_sha256"]:
                raise ValueError(f"Original preservation failed: {path}")
        if baselines[model_id]["status"] != "loaded_forward_smoke_passed":
            raise ValueError(f"Baseline forward check failed: {model_id}")
        inventory.append({"model_id": model_id, "level": 0, "checkpoint": original["copy"],
                          "checkpoint_sha256": original["checkpoint_sha256"], "kind": "original_copy",
                          "local_forward_passed": True, "tensorrt_engines": {},
                          "new_coco_metrics": None, "archived_baseline_metrics": original["archived_validation_metrics"]})
        status_path = args.portfolio / "experiments" / model_id / args.run_id / "status.json"
        status = json.loads(status_path.read_text()) if status_path.exists() else {"status": "not_started", "candidates": []}
        inventory[-1]["macs"] = status.get("baseline_macs")
        inventory[-1]["parameters"] = baselines[model_id]["parameters"]
        rows = status["candidates"]
        complete = status["status"] == "local_physical_candidates_complete" and len(rows) == 9
        if not complete and not args.allow_incomplete:
            raise ValueError(f"{model_id}: needs nine finished physical candidates; got {len(rows)} ({status['status']})")
        previous_macs = status.get("baseline_macs", float("inf"))
        previous_parameters = status.get("baseline_parameters", float("inf"))
        for level, candidate in enumerate(rows, start=1):
            if candidate["level"] != level or not candidate["fresh_process_forward_passed"] or not candidate["backward_smoke_passed"]:
                raise ValueError(f"Incomplete structural checks: {model_id} P{level}")
            path = args.portfolio / candidate["checkpoint"]
            if sha256(path) != candidate["checkpoint_sha256"]:
                raise ValueError(f"Candidate changed: {path}")
            measured_macs = candidate.get("macs", candidate.get("conv_linear_macs"))
            if not (measured_macs < previous_macs and candidate["parameters"] < previous_parameters):
                raise ValueError(f"Complexity not strictly decreasing: {model_id} P{level}")
            previous_macs, previous_parameters = measured_macs, candidate["parameters"]
            inventory.append({**candidate, "macs": measured_macs, "flops": measured_macs * 2,
                              "kind": "physical_pruned_unfinetuned",
                              "tensorrt_engines": {}, "new_coco_metrics": None,
                              "evidence": str(status_path.relative_to(args.portfolio))})
        families.append({"model_id": model_id, "local_status": status["status"], "pruned_count": len(rows),
                         "baseline_macs": status.get("baseline_macs"), "macs_convention": status.get("macs_convention"),
                         "max_macs_reduction": rows[-1]["actual_macs_reduction"] if rows else None})
    result = {"schema_version": 1, "scope": "Physical checkpoint inventory; NOT an RL deployment catalog",
              "originals_unchanged_sha256_verified": True, "original_count": 5,
              "pruned_count": len(inventory) - 5, "engine_count": 0,
              "recovery_training": "pending", "complete_coco_validation": "pending_gpu",
              "families": families, "models": inventory}
    destination = args.portfolio / "candidate_inventory.json"
    temp = destination.with_suffix(".tmp")
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    temp.replace(destination)
    lines = ["# 本地结构剪枝结果", "",
             f"已核验：5 个原模型独立副本，{len(inventory)-5} 个物理剪枝 checkpoint，0 个 TensorRT engine。",
             "原权重 SHA-256 保持不变。剪枝版尚未恢复训练，完整 COCO 指标待服务器验证。", "",
             "## 各族档位", "",
             "MACs 包括卷积、线性和 attention 矩阵乘（batch=1）；FLOPs=2×MACs。",
             "YOLO 只计部署 one2one 分支的 MACs；参数量保留训练双分支。", "",
             "| 模型 | 档位 | 参数量（M） | MACs（G） | MACs 降幅 | 本地状态 |", "|---|---:|---:|---:|---:|---|"]
    for candidate in inventory:
        measured = candidate.get("macs")
        mac_label = f"{measured/1e9:.3f}" if measured is not None else "待测"
        lines.append(f"| {candidate['model_id']} | P{candidate['level']:02d} | "
                     f"{candidate['parameters']/1e6:.3f} | {mac_label}")
        reduction = candidate.get("actual_macs_reduction", 0)
        lines[-1] += f" | {reduction:.2%} | {'原副本前向通过' if candidate['level']==0 else '前向/反向/重载通过，未恢复'} |"
    lines += ["", "## 验收边界", "",
              "- 各族剪枝档位参数量与 MACs 严格递减；每个已列剪枝文件有 SHA 和新进程前向记录。",
              "- 两张图的 COCO smoke 仅用于检验推理/评分入口，不用作候选精度。",
              "- 高压缩版本可能检测精度很低；完整 COCO、恢复训练和精度范围筛选仍待完成。",
              "- 原权重保留原始序列化格式；剪枝权重为 FP32 模型对象，不能按文件大小比较结构压缩率。",
              "- 原始/剪枝权重统一位于 models/；pilot 已归档到 experiments/，不计入最终十档。", ""]
    (args.portfolio / "STRUCTURAL_RESULTS.md").write_text("\n".join(lines))
    print(json.dumps({k: v for k, v in result.items() if k != "models"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
