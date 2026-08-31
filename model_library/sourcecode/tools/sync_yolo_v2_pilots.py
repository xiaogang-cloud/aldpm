#!/usr/bin/env python3
"""Download closed pilot checkpoints and verified COCO records to the local library."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(4 * 1024 ** 2), b""):
            h.update(part)
    return h.hexdigest()


def dump(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


FIELDS = ["AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR_max1",
          "AR_max10", "AR_max100", "AR_small", "AR_medium", "AR_large", "images", "ground_truth_boxes", "detections"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--remote", required=True)
    parser.add_argument("--ssh-command", required=True)
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    args.records.mkdir(parents=True, exist_ok=True)
    verified = {}
    remote_path = args.remote.split(":", 1)[1].rstrip("/")
    while True:
        try:
            subprocess.run(["rsync", "-az", "--partial", "--exclude=*.pt", "--exclude=*.lock",
                            "--exclude=*.tmp", "--exclude=local_sync*", "-e", args.ssh_command,
                            args.remote.rstrip("/") + "/", str(args.portfolio) + "/"], check=True, timeout=240)
            wanted = {}
            for path in args.portfolio.glob("experiments/*/pilot_structures/status.json"):
                report = json.loads(path.read_text())
                for c in report.get("candidates", []):
                    for stage in ("raw", "bn"):
                        if stage + "_checkpoint" in c:
                            rel = str(Path(c[stage + "_checkpoint"]).relative_to(remote_path))
                            wanted[rel] = c[stage + "_sha256"]
            for path in args.portfolio.glob("experiments/*/*/epoch*.json"):
                value = json.loads(path.read_text())
                wanted[str(Path(value["checkpoint"]).relative_to(remote_path))] = value["sha256"]
            for path in args.portfolio.glob("experiments/*/*/completed.json"):
                value = json.loads(path.read_text())
                wanted[str(Path(value["checkpoint"]).relative_to(remote_path))] = value["checkpoint_sha256"]
            needed = [name for name, h in wanted.items() if verified.get(name) != h]
            if needed:
                files = args.portfolio / "local_sync_files.txt"
                files.write_text("\n".join(needed) + "\n")
                subprocess.run(["rsync", "-az", "--partial", "--files-from=" + str(files), "-e", args.ssh_command,
                                args.remote.rstrip("/") + "/", str(args.portfolio) + "/"], check=True, timeout=600)
                for name in needed:
                    if digest(args.portfolio / name) != wanted[name]:
                        raise ValueError("Checkpoint SHA mismatch: " + name)
                    verified[name] = wanted[name]
            completed = []
            for path in args.portfolio.glob("validation/*/verified_artifacts.json"):
                proof = json.loads(path.read_text())
                for name, h in proof["files"].items():
                    relative = str((path.parent / name).relative_to(args.portfolio))
                    if verified.get(relative) != h:
                        if digest(path.parent / name) != h:
                            raise ValueError("COCO artifact mismatch: " + relative)
                        verified[relative] = h
                final_rel = f"experiments/{proof['model_id']}/p{proof['level']:02d}_finetune/finetuned.pt"
                if verified.get(final_rel) != proof["checkpoint_sha256"]:
                    continue
                metrics = json.loads((path.parent / "metrics.json").read_text())
                assert all(f in metrics for f in FIELDS)
                assert metrics["images"] == 16473 and metrics["ground_truth_boxes"] == 121644
                tag = path.parent.name
                text = f"# {tag}：V2 微调 pilot\n\n完整固定 val，3 epochs 完整 train 恢复，epoch3 EMA。原始模型未改动。\n\n"
                text += f"模型 SHA256：`{proof['checkpoint_sha256']}`。\n\n| 指标 | 实测值 |\n|---|---:|\n"
                for f in FIELDS:
                    text += f"| {f} | {metrics[f]} |\n"
                text += "\n以上为已验证本地原始 JSON 的结果；不是训练探针或 Ultralytics 内部 mAP。\n"
                (args.records / (tag + ".md")).write_text(text)
                completed.append(tag)
            state_path = args.portfolio / "pilot_queue_status.json"
            state = json.loads(state_path.read_text()) if state_path.exists() else {}
            dump(args.portfolio / "local_sync_status.json", {
                "status": "synced", "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "remote_status": state.get("status"), "current": state.get("current"),
                "verified_checkpoints": len([x for x in verified if x.endswith(".pt")]),
                "verified_full_val": completed, "hashes": verified})
            (args.records / "README.md").write_text(
                "# YOLO V2 剪枝与微调 pilot\n\n"
                "三族各轻、中、重三个 pilot；其余档位需根据 pilot 实测确定，未宣称已完成 30 个最终模型。\n\n"
                f"远程状态：{state.get('status', 'preparing')}；当前：{state.get('current', 'preparing')}。\n\n"
                f"本地已核验完整 COCO：{len(completed)}/9。\n\n" +
                "\n".join(f"- [{tag}]({tag}.md)" for tag in completed) + "\n")
            print(time.strftime("%H:%M:%S"), state.get("current"), "verified_val", len(completed), flush=True)
            if state.get("status") in {"failed", "pilots_complete_pending_grid_selection"}:
                return
        except Exception as error:
            dump(args.portfolio / "local_sync_status.json", {
                "status": "retrying", "error": str(error),
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
            print(type(error).__name__, str(error), flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
