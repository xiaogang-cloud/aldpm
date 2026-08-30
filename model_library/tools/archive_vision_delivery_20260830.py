#!/usr/bin/env python3
"""Download the five selected, already-evaluated checkpoints; never train/evaluate.

Only promotes .partial files after exact SHA-256 and size verification. Existing
complete files are immutable. A single local lock prevents duplicate downloaders.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CONTROL = ROOT / "runs/final_delivery_20260830"
REMOTE = "/root/autodl-tmp/aldpm/"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-i",
       "/Users/kevin6366/.ssh/codex_amacmini", "-p", "17536"]
HOST = "root@connect.westd.seetacloud.com"
SSD = "ssd_snapshot_20260830_ampfix/"
SSD_RUN = "runs/vision_ssd_pro6000_b256_ampfix_20260830/"
SPECS = [
    ("V1", "vgg19_ssd", 16, SSD + SSD_RUN + "vgg19_ssd", "last.pt",
     "validation_coco_last_epoch016_gpu1_20260830", "V1_vgg19_ssd_PRO6000_20260830",
     "vgg19_ssd_epoch16_selected_coco.pt", "08a369407e1ae89f8c0df50e0b0facb90abd2606ec46793ab4670d2ac8eace54"),
    ("V2", "resnet50_ssd", 16, SSD + SSD_RUN + "resnet50_ssd", "last.pt",
     "validation_coco_last_epoch016_20260830", "V2_resnet50_ssd_PRO6000_20260830",
     "resnet50_ssd_epoch16_selected_coco.pt", "81f4249e596d0a68dc12108bd507e8b02e144b20e0fb72827ad7852d85fb3d03"),
    ("V3", "yolo26_native", 14, "runs/vision_pro6000_2gpu/yolo26_native", "weights/best.pt",
     "validation_coco", "V3_yolo26_native_PRO6000x2_20260828", "yolo26_native_epoch14_best.pt",
     "6512955bc4c0b26257c23313d67b504f2ce1066cb4d050f71d33b21f560b5048"),
    ("V4", "yolo26_mnv4", 13, "runs/vision_pro6000_2gpu/yolo26_mnv4", "weights/best.pt",
     "validation_coco", "V4_yolo26_mnv4_PRO6000x2_20260828", "yolo26_mnv4_epoch13_best.pt",
     "3ed8862fc0064d860cd072c4c410a71d277ebe8061a3c51317b6a6fc0df5b8b6"),
    ("V5", "yolo26_effv2s", 6, "runs/vision_pro6000_20260830_noamp/yolo26_effv2s", "weights/best.pt",
     "validation_coco", "V5_yolo26_effv2s_PRO6000x2_20260830", "yolo26_effv2s_epoch06_best.pt",
     "39285d77d53721fb4058c6496285dd5e6a9e39819d16971db5c669151c392b5c"),
]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    os.replace(tmp, path)


def build_inventory():
    models, files = [], []
    for ident, model, epoch, run, weight, evaluation, folder, name, sha in SPECS:
        local_run = run.removeprefix(SSD)
        checkpoint = "trained_weights/" + folder + "/" + name
        models.append(dict(id=ident, model_id=model, epoch=epoch, checkpoint=checkpoint,
                           checkpoint_sha256=sha, evaluation=local_run + "/" + evaluation,
                           readme=checkpoint[:-3] + ".md", input_size=416 if ident in ("V1", "V2") else 640,
                           selection="higher canonical AP50-95 among evaluated loss-best/last candidates"
                           if ident in ("V1", "V2") else "training validation fitness best"))
        files.append(dict(id=ident, remote=REMOTE + run + "/" + weight, local=checkpoint,
                          expected_sha256=sha, kind="checkpoint"))
        names = [evaluation + "/" + n for n in
                 ("metrics.json", "ground_truth.coco.json", "detections.coco.json")]
        names += ["config.yaml", "metrics.jsonl", "provenance.json"] if ident in ("V1", "V2") else ["args.yaml", "results.csv"]
        for n in names:
            files.append(dict(id=ident, remote=REMOTE + run + "/" + n,
                              local=local_run + "/" + n, kind="evidence"))
    for name in ("v1_last_gpu1_20260830", "v1_coco_compare_20260830", "v2_coco_compare_20260830"):
        files.append(dict(id="shared", remote=REMOTE + SSD + "runs/" + name + "/state.json",
                          local="runs/" + name + "/state.json", kind="provenance"))
    program = """import pathlib,hashlib,json
files = json.loads(%r)
for item in files:
 p=pathlib.Path(item['remote'])
 item['bytes']=p.stat().st_size
 with p.open('rb') as f: item['sha256']=hashlib.file_digest(f,'sha256').hexdigest()
 if p.name=='metrics.json': item['metrics']=json.loads(p.read_text())
print(json.dumps(files))
""" % json.dumps(files)
    result = subprocess.run(SSH + [HOST, "/root/miniconda3/bin/python", "-"], input=program,
                            text=True, capture_output=True, check=True, timeout=180)
    files = json.loads(result.stdout)
    for f in files:
        if f.get("expected_sha256") and f["expected_sha256"] != f["sha256"]:
            raise RuntimeError("Remote checkpoint changed: " + f["remote"])
        if "metrics" in f:
            assert f["metrics"]["images"] == 16473 and f["metrics"]["ground_truth_boxes"] == 121644
            next(m for m in models if m["id"] == f["id"])["metrics"] = f["metrics"]
    return dict(created_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), split="val", models=models, files=files)


def verified(path, item):
    return path.is_file() and path.stat().st_size == item["bytes"] and digest(path) == item["sha256"]


def download(item, known):
    dest = ROOT / item["local"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if not verified(dest, item):
            raise RuntimeError("Existing file mismatch; preserving it: " + str(dest))
        known[item["sha256"]] = dest
        return
    partial = dest.with_name(dest.name + ".partial")
    if not verified(partial, item):
        same = known.get(item["sha256"])
        if same:
            # Reuse the already-verified identical GT instead of downloading it five times.
            shutil.copyfile(same, partial)
        else:
            print("TRANSFER", item["id"], item["local"], item["bytes"], flush=True)
            subprocess.run(["rsync", "--append", "--partial", "--compress", "--timeout=120",
                            "-e", " ".join(SSH), HOST + ":" + item["remote"], str(partial)], check=True)
    if not verified(partial, item):
        raise RuntimeError("Incomplete or SHA-256 mismatch; preserving partial: " + str(partial))
    # Link creates the destination exclusively; never overwrite a concurrently created file.
    os.link(partial, dest)
    partial.unlink()
    known[item["sha256"]] = dest
    print("VERIFIED", item["local"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-only", action="store_true")
    args = parser.parse_args()
    CONTROL.mkdir(parents=True, exist_ok=True)
    with (CONTROL / "download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = CONTROL / "manifest.json"
        manifest = build_inventory() if args.inventory_only or not manifest_path.exists() else json.loads(manifest_path.read_text())
        write_json(manifest_path, manifest)
        state = dict(status="running", pid=os.getpid(), verified=[], current=None)
        try:
            known = {}
            # Small metadata first, then completed existing files, V2 weight, other weights, detections.
            def priority(f):
                return (0 if f["bytes"] < 100000 else 1 if (ROOT / f["local"]).exists()
                        else 2 if f["id"] == "V2" and f["kind"] == "checkpoint"
                        else 3 if f["kind"] == "checkpoint" else 4)
            for item in sorted(manifest["files"], key=priority):
                state["current"] = item["local"]
                write_json(CONTROL / "state.json", state)
                if args.inventory_only and item["bytes"] >= 100000:
                    if verified(ROOT / item["local"], item):
                        state["verified"].append(item["local"])
                    continue
                download(item, known)
                state["verified"].append(item["local"])
            state.update(status="inventory_ready" if args.inventory_only else "files_verified", current=None)
        except BaseException as exc:
            state.update(status="failed", error=repr(exc))
            raise
        finally:
            state["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            write_json(CONTROL / "state.json", state)


if __name__ == "__main__":
    main()
