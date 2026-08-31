#!/usr/bin/env python3
"""Freeze locally verified Native full-val results, including measured throughput."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


ap = argparse.ArgumentParser()
ap.add_argument("--portfolio", type=Path, required=True)
ap.add_argument("--records", type=Path, required=True)
ap.add_argument("--model-id", default="yolo26_native", choices=["yolo26_native", "yolo26_mnv4", "yolo26_effv2s"])
args = ap.parse_args()
p = args.portfolio.resolve()
model_id = args.model_id
short_name = model_id.removeprefix("yolo26_")
run = p / "experiments" / model_id
manifest = json.loads((run / "final_manifest.json").read_text())
performance_proof = json.loads((run / "performance_artifacts_verified.json").read_text())
policy_path = run / "resolved_execution_policy.json"
parallel_jobs = json.loads(policy_path.read_text())["concurrent_jobs"] if policy_path.exists() else 4
fields = "AP50_95 AP50 AP75 AP_small AP_medium AP_large AR_max1 AR_max10 AR_max100 AR_small AR_medium AR_large images ground_truth_boxes detections".split()
rows = []
for row in manifest["models"]:
    folder = p / row["validation"]
    proof = json.loads((folder / "verified_artifacts.json").read_text())
    assert sha(p / row["checkpoint"]) == row["checkpoint_sha256"] == proof["checkpoint_sha256"]
    for name, expected in proof["files"].items():
        assert sha(folder / name) == expected
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics == row["metrics"] and all(k in metrics for k in fields)
    performance = json.loads((folder / "performance.json").read_text())
    assert sha(folder / "performance.json") == performance_proof["performance_sha256"][row["validation"] + "/performance.json"]
    assert performance["images"] == metrics["images"] == 16473
    assert metrics["ground_truth_boxes"] == 121644
    assert performance["batch_size"] == int(proof["command"][proof["command"].index("--batch-size") + 1]) and performance["precision"] == "FP32"
    item = dict(row, metrics=metrics, inference_performance=performance, command=proof["command"],
                raw_evidence_local_sha256={name: sha(folder / name) for name in (*proof["files"], "performance.json")})
    parallel_activity = run / "full_val_activity" / (row.get("source_candidate", "p00") + ".json")
    item["validation_concurrency_limit"] = parallel_jobs if parallel_activity.exists() else 1
    item["throughput_scope"] = "Image reading, preprocessing, model inference and postprocessing; excludes COCO statistics. Parallel validation throughput is not isolated batch1 device latency."
    rows.append(item)
report = {"model_id": model_id, "status": manifest["status"], "models": rows,
          "metrics": fields, "gradient_updates": 0, "bn_recalibration": False,
          "quality_gate": {"AP50_95": .1, "AR_max100": .2},
          "original_val": {"images": 16473, "ground_truth_boxes": 121644},
          "precision": "strict FP32; TF32 disabled", "not_tensorrt": True}
gpu_path = run / "parallel_gpu_summary.json"
if gpu_path.exists():
    report["parallel_gpu_telemetry"] = json.loads(gpu_path.read_text())
args.records.mkdir(parents=True, exist_ok=True)
(args.records / f"{short_name}_inference_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
lines = [f"# {model_id}：完整推理实验记录", "", f"本次已验收的{len(rows)}个模型。所有权重、COCO指标、GT、预测框均核验SHA256，以下同时记录实测吞吐。", "",
         "固定原始 val：16,473图、121,644 GT；640输入，严格FP32（关闭TF32），无微调、无BN重校准。", "",
         "吞吐为图像读取、预处理、模型推理及后处理的总吞吐，不含COCO统计。并发验证的单任务吞吐不能作为独占GPU延迟，也不是TensorRT结果。", "",
         "| 档位 | 参数量 | GMAC | MAC降幅 | AP50:95 | AP50 | AR100 | 实测图/秒 | batch | 并发上限 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for row in rows:
    tag = f"{model_id}__p{row['level']:02d}"
    m, perf = row["metrics"], row["inference_performance"]
    lines.append(f"| [P{row['level']:02d}]({tag}__inference.md) | {row['parameters']:,} | {row['macs']/1e9:.6f} | {row.get('actual_macs_reduction',0):.2%} | {m['AP50_95']:.6f} | {m['AP50']:.6f} | {m['AR_max100']:.6f} | {perf['images_per_second']:.2f} | {perf['batch_size']} | {row['validation_concurrency_limit']} |")
    detail = [f"# {tag}：完整推理记录", "", f"权重：[本地文件]({p / row['checkpoint']})；SHA256：`{row['checkpoint_sha256']}`。", "",
              f"参数量：{row['parameters']:,}；GMAC：{row['macs']/1e9:.6f}；MAC降幅：{row.get('actual_macs_reduction',0):.2%}。", "",
              "固定原始val；严格FP32，关闭TF32；无微调、无BN重校准。权重和下列原始证据均已本地核验哈希。", "",
              "| 指标 | 实测值 |", "|---|---:|"]
    detail += [f"| {field} | {m[field]} |" for field in fields]
    detail += ["", f"推理阶段耗时：{perf['inference_seconds']:.3f}秒；图像吞吐：{perf['images_per_second']:.3f}张/秒；含COCO统计总耗时：{perf['total_seconds']:.3f}秒。", "",
               f"batch={perf['batch_size']}，workers={perf['workers']}，验证并发上限={row['validation_concurrency_limit']}。吞吐包括读取、预处理、推理和后处理；不是独占GPU延迟，也不是TensorRT结果。", ""]
    for name in ("metrics.json", "ground_truth.coco.json", "detections.coco.json", "performance.json"):
        detail.append(f"- [{name}]({p / row['validation'] / name})；SHA256：`{row['raw_evidence_local_sha256'][name]}`。")
    detail += ["", "验证命令：", "", "```text", " ".join(row["command"]), "```", ""]
    (args.records / (tag + "__inference.md")).write_text("\n".join(detail))
lines += ["", f"每个档位链接中包含全部15项COCO指标；机器可读完整记录见 [{short_name}_inference_results.json]({short_name}_inference_results.json)。预测框和GT的JSON保留在模型库对应 `validation/` 目录。", ""]
if "parallel_gpu_telemetry" in report:
    gpu = report["parallel_gpu_telemetry"]
    lines += [f"最多{parallel_jobs}路验证实测GPU利用率：平均 {gpu['mean_gpu_util_percent']:.2f}%，峰值 {gpu['peak_gpu_util_percent']:.0f}%，峰值显存 {gpu['peak_memory_mib']/1024:.2f} GiB。平均值包含启动和CPU COCO统计阶段，不能据此宣称推理阶段持续达到85%。", ""]
(args.records / f"{short_name}_inference_results.md").write_text("\n".join(lines))
print("recorded", len(rows), "models, all 15 COCO fields plus measured inference performance")
