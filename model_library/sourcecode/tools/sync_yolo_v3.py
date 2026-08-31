#!/usr/bin/env python3
"""Continuously copy closed V3 artifacts and publish hash-verified local records."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

FIELDS = "AP50_95 AP50 AP75 AP_small AP_medium AP_large AR_max1 AR_max10 AR_max100 AR_small AR_medium AR_large images ground_truth_boxes detections".split()


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def read(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--portfolio", type=Path, required=True)
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--remote", required=True)
    ap.add_argument("--ssh-command", required=True)
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    p, docs = args.portfolio, args.records
    p.mkdir(parents=True, exist_ok=True)
    docs.mkdir(parents=True, exist_ok=True)
    verified = {}
    originals_cache = {}
    audited = set()
    delivery_done = {}

    def verify(relative, expected):
        path = p / relative
        stamp = (expected, path.stat().st_size, path.stat().st_mtime_ns)
        if verified.get(relative) != stamp:
            if digest(path) != expected:
                raise ValueError("SHA256 mismatch: " + relative)
            verified[relative] = stamp

    def sync(extra=()):
        subprocess.run(["rsync", "-az", "--partial", *extra, "-e", args.ssh_command,
                        args.remote.rstrip("/") + "/", str(p) + "/"], check=True, timeout=600)

    while True:
        try:
            sync(["--exclude=*.pt", "--exclude=*.lock", "--exclude=*.tmp", "--exclude=local_sync*"])
            wanted = {r["copy"]: r["checkpoint_sha256"] for r in read(p / "originals_manifest.json", {}).get("models", [])}
            retention = read(p / "manifests/local_weight_retention_policy.json", {})
            patterns = ["experiments/seeds/*.json", "experiments/*/candidates/*.json"]
            if retention.get("download_rejected_trial_weights", True):
                patterns.append("experiments/*/trials/*.json")
            for pattern in patterns:
                for path in p.glob(pattern):
                    row = read(path)
                    if row.get("checkpoint_retention") == "reconstructable_from_original_trace":
                        continue
                    if "checkpoint" in row and "checkpoint_sha256" in row:
                        wanted[row["checkpoint"]] = row["checkpoint_sha256"]
            final = []
            for path in p.glob("experiments/*/final_manifest.json"):
                final.extend(read(path)["models"])
            proofs = [read(path) | {"directory": str(path.parent.relative_to(p))} for path in p.glob("validation/*/verified_artifacts.json")]
            for r in final + proofs:
                wanted[r["checkpoint"]] = r["checkpoint_sha256"]
            needed = []
            for name, expected in wanted.items():
                if not (p / name).exists() or digest(p / name) != expected:
                    needed.append(name)
            if needed:
                listing = p / "local_sync_files.txt"
                listing.write_text("\n".join(needed) + "\n")
                sync(["--files-from=" + str(listing)])
            for name, expected in wanted.items():
                verify(name, expected)
            # These local sidecars supersede the queue's auxiliary channel map
            # for depthwise inputs; inference and pruning weights are unchanged.
            for metadata in p.glob("experiments/*/candidates/c*.json"):
                if metadata.name.endswith(".local_channel_audit.json"):
                    continue
                row = read(metadata)
                key = row["checkpoint_sha256"]
                if key in audited:
                    continue
                import torch
                torch.set_num_threads(2)
                from model_library.pruning.local import RawDetector, assert_finite
                from model_library.pruning.yolo_v3 import load_original, fingerprint
                from model_library.pruning.yolo_v3_channel_audit import audit_channels
                model_id = row["model_id"]
                if model_id not in originals_cache:
                    original = next(r for r in read(p / "originals_manifest.json")["models"] if r["model_id"] == model_id)
                    originals_cache[model_id] = RawDetector(load_original(p, original, "cpu"), model_id)
                candidate = torch.load(p / row["checkpoint"], map_location="cpu", weights_only=False)
                result = audit_channels(originals_cache[model_id], RawDetector(candidate["model"], model_id), row["operations_from_original"])
                network = candidate["model"].float().eval()
                assert fingerprint(network) == row["state_fingerprint"]
                with torch.inference_mode():
                    assert_finite(network(torch.zeros(1, 3, 640, 640)))
                assert fingerprint(network) == row["state_fingerprint"]
                result["local_forward_verified"] = {"device": "cpu", "input_shape": [1, 3, 640, 640], "finite_decoded_output": True, "state_unchanged": True}
                result["checkpoint_sha256"] = key
                result["supersedes"] = "auxiliary original_channel_maps in candidate metadata; accounts for coupled depthwise input/output slicing"
                write(metadata.with_suffix(".local_channel_audit.json"), result)
                audited.add(key)
                del candidate, network
            complete = {}
            for proof in proofs:
                for name, expected in proof["files"].items():
                    verify(proof["directory"] + "/" + name, expected)
                metrics = read(p / proof["directory"] / "metrics.json")
                assert metrics == proof["metrics"] and all(f in metrics for f in FIELDS)
                assert metrics["images"] == 16473 and metrics["ground_truth_boxes"] == 121644
                tag = proof["tag"]
                text = f"# {tag}\n\nV3 无微调、无 BN 重校准。固定原始 val；以下15项均为完整 COCO 实测。\n\n"
                text += f"权重：[本地文件]({p / proof['checkpoint']})；SHA256：`{proof['checkpoint_sha256']}`。\n\n"
                text += f"质量门槛：{'通过' if proof['quality_passed'] else '未通过，禁止入库'}。此项完整 val 已完成，不代表已被选为最终档位。\n\n"
                text += "| 指标 | 实测值 |\n|---|---:|\n" + "".join(f"| {f} | {metrics[f]} |\n" for f in FIELDS)
                text += f"\n原始证据：[metrics.json]({p / proof['directory'] / 'metrics.json'})。\n\n评估命令：\n\n```text\n{' '.join(proof['command'])}\n```\n"
                (docs / (tag + ".md")).write_text(text)
                complete[proof["directory"]] = tag
            for row in final:
                assert row["validation"] in complete
                assert row["metrics"]["AP50_95"] >= .1 and row["metrics"]["AR_max100"] >= .2
                if row["level"]:
                    assert row["checkpoint_sha256"] in audited
                tag = f"{row['model_id']}__p{row['level']:02d}"
                text = f"# {tag}：最终档位\n\n权重：[本地文件]({p / row['checkpoint']})。SHA256：`{row['checkpoint_sha256']}`。\n\n"
                text += f"参数量：{row['parameters']:,}；GMAC：{row['macs']/1e9:.6f}；MAC 降幅：{row.get('actual_macs_reduction', 0):.4%}。\n\n"
                text += "无微调、无 BN 重校准。完整固定 val 的15项指标，权重与原始 JSON 已核验 SHA256。\n\n"
                text += "| 指标 | 实测值 |\n|---|---:|\n" + "".join(f"| {f} | {row['metrics'][f]} |\n" for f in FIELDS)
                text += f"\n[完整验证证据]({docs / (complete[row['validation']] + '.md')})。\n"
                (docs / (tag + "__final.md")).write_text(text)
            final_families = {r["model_id"] for r in final}
            for model_id in final_families:
                family_dir = p / "experiments" / model_id
                manifest_path = family_dir / "final_manifest.json"
                perf_proof = family_dir / "performance_artifacts_verified.json"
                if not perf_proof.exists():
                    continue
                signature = digest(manifest_path) + digest(perf_proof)
                if delivery_done.get(model_id) != signature:
                    subprocess.run([sys.executable, str(Path(__file__).with_name("record_native_inference_results.py")),
                                    "--portfolio", str(p), "--records", str(docs), "--model-id", model_id], check=True)
                    delivery_done[model_id] = signature
            state = read(p / "run_status.json", {})
            activity = read(p / "activity.json", {})
            summary = {"status": "synced", "remote_status": state.get("status", "seed_validation"),
                       "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "activity": activity,
                       "verified_checkpoints": len(wanted), "verified_full_val": list(complete.values()),
                       "final_models": len(final), "channel_audited_candidates": len(audited),
                       "detailed_inference_records_families": sorted(delivery_done),
                       "hashes": {k: v[0] for k, v in verified.items()}}
            write(p / "active_models.json", {"version": "V3_raw_20260831", "updated_at": summary["updated_at"],
                "selection": "Only this version's final, full-val-qualified and locally hash-verified models",
                "excluded_versions": ["pruning_portfolio_20260831 YOLO candidates", "yolo_pruning_portfolio_v2_20260831"],
                "quality_gate": {"AP50_95": .1, "AR_max100": .2}, "models": final})
            model_readme = "# 本次正式 YOLO 权重\n\n仅使用V3本次版本；原始独立副本和通过完整val的最终档位统一放在本目录。旧版YOLO和失败提案不纳入正式清单。\n\n"
            model_readme += f"已完整验收并同步：{len(final)}/30。尚未完成模型族的P00是原始副本，不代表该族九档已完成。\n\n"
            model_readme += "| 模型族 | 档位 | PT文件 | AP50:95 | AR100 |\n|---|---|---|---:|---:|\n"
            for row in sorted(final, key=lambda r: (r["model_id"], r["level"])):
                filename = Path(row["checkpoint"]).name
                model_readme += f"| {row['model_id']} | P{row['level']:02d} | [{filename}]({filename}) | {row['metrics']['AP50_95']:.6f} | {row['metrics']['AR_max100']:.6f} |\n"
            model_readme += "\n正式机器可读清单：[active_models.json](../active_models.json)。原始权重不改动；已有历史文件保留但不用于本次正式模型选择。\n"
            model_readme += '\n## sourcecode 推理入口\n\n| 权重组 | P0–P9共用脚本 |\n|---|---|\n| YOLO26 Native | [v3_yolo26_native/infer.py](../../sourcecode/v3_yolo26_native/infer.py) |\n| MobileNetV4 | [v4_yolo26_mnv4/infer.py](../../sourcecode/v4_yolo26_mnv4/infer.py) |\n| EfficientNetV2-S | [v5_yolo26_effv2s/infer.py](../../sourcecode/v5_yolo26_effv2s/infer.py) |\n\n通过`--level 0`至`--level 9`选择统一归档中同SHA256的权重；默认0。[完整命令与50份权重索引](../../pruning_models_final_20260831/models/README.md)。\n'
            (p / "models/README.md").write_text(model_readme)
            write(p / "local_sync_status.json", summary)
            text = f"# YOLO V3 无微调实验\n\n远端状态：{summary['remote_status']}。本地最终档位：{len(final)}/30；完整 val（含种子和候选）：{len(complete)}。\n\n"
            text += "原始权重和旧实验均保留。完整 val 参与候选验收，不能称为未参与选择的测试集。探针使用 train 子集，不混入本表。\n\n"
            for family in ("yolo26_native", "yolo26_mnv4", "yolo26_effv2s"):
                text += f"## {family}\n\n| 档位 | 参数量 | GMAC | MAC降幅 | " + " | ".join(FIELDS) + " |\n"
                text += "|" + "---|" * (4 + len(FIELDS)) + "\n"
                for row in sorted([r for r in final if r["model_id"] == family], key=lambda r: r["level"]):
                    tag = f"{family}__p{row['level']:02d}"
                    text += f"| [P{row['level']:02d}]({tag}__final.md) | {row['parameters']} | {row['macs']/1e9:.6f} | {row.get('actual_macs_reduction',0):.2%} | " + " | ".join(str(row["metrics"][f]) for f in FIELDS) + " |\n"
                text += "\n"
            text += "## 已完成完整 val 的候选 / 对照\n\n" + "\n".join(f"- [{tag}]({tag}.md)" for tag in complete.values()) + "\n"
            (docs / "README.md").write_text(text)
            print(summary["updated_at"], summary["remote_status"], "formal", len(complete), "final", len(final), flush=True)
            if args.once or state.get("status") == "failed" or (state.get("status") in ("complete", "partial_quality_or_range_shortfall") and final_families <= delivery_done.keys()):
                return
        except Exception as error:
            write(p / "local_sync_status.json", {"status": "retrying", "error": str(error), "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            print(type(error).__name__, str(error), flush=True)
            if args.once:
                raise
        time.sleep(30)


if __name__ == "__main__":
    main()
