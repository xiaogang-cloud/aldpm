#!/usr/bin/env python3
"""User-authorized V5 -> V1/V2 queue. Fail closed; never retry or change recipes."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "runs/queue_20260830"
FORMAL = "runs/vision_pro6000_20260830"
SMOKE = "runs/smoke_pro6000_20260830"
STATE: dict = {"status": "starting", "active": [], "completed": []}
LIVE: list = []
SOURCES = {"v5": "codex/dev_yolo26_effv2s@834d982062cd23e0e577d9feecc5e6ec7bdb993b",
           "v1": "codex/dev_vgg19_simp@0f71227f33a448441c8c14e8d87312e153e69f33",
           "v2": "codex/dev_resnet50_simp@3d6ebbd357bc27d18c3c2f2c10c73e08bcd70e9f"}
WEIGHTS = {"efficientnet_v2_s-dd5fe13b.pth": "dd5fe13b1d60ec15317ccc8ca158186e134d3366c3dde9cb9a4e301f2dc66c74",
           "vgg19-imagenet.safetensors": "f1d6168fc93b254952fe4d9d2233a293c5144aa4dd4688816a72841e54872cda",
           "resnet50-11ad3fa6.pth": "11ad3fa62ca79e40addfd354a8ec4b7c75143b3038b8d2a807fbc68deab379ca"}


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def save_state():
    STATE["updated_at"] = stamp()
    temp = QUEUE / "state.json.tmp"
    temp.write_text(json.dumps(STATE, indent=2), encoding="utf-8")
    temp.replace(QUEUE / "state.json")


def history(job, complete=False):
    path = ROOT / job["history"]
    if not path.exists():
        if complete:
            raise RuntimeError(f"missing history: {path}")
        return []
    text = path.read_text()
    # Ignore a partially written final row while a trainer is alive.
    if not complete and text and not text.endswith("\n"):
        text = text.rsplit("\n", 1)[0] + "\n"
    rows = list(csv.DictReader(text.splitlines())) if path.suffix == ".csv" else [json.loads(s) for s in text.splitlines() if s.strip()]
    for row in rows:
        for key, value in row.items():
            if value is None or not math.isfinite(float(value)):
                raise RuntimeError(f"invalid metric in {path}: {key}={value}")
    if complete and (len(rows) != job["epochs"] or [int(r["epoch"]) for r in rows] != list(range(1, job["epochs"] + 1))):
        raise RuntimeError(f"incomplete epoch sequence: {path}")
    return rows


def verify(job):
    if job["kind"] == "train":
        history(job, complete=True)
        for name in ("best.pt", "last.pt"):
            path = ROOT / job["weights"] / name
            if not path.is_file() or path.stat().st_size < 1_000_000:
                raise RuntimeError(f"missing/truncated checkpoint: {path}")
            with zipfile.ZipFile(path) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError(f"corrupt checkpoint: {path}")
    else:
        output = ROOT / job["output"]
        for name in ("metrics.json", "ground_truth.coco.json", "detections.coco.json"):
            if not (output / name).is_file():
                raise RuntimeError(f"missing validation artifact: {output / name}")
        metrics = json.loads((output / "metrics.json").read_text())
        if metrics["images"] != 16473 or metrics["ground_truth_boxes"] != 121644:
            raise RuntimeError("validation dataset count mismatch")
        if not all(math.isfinite(float(v)) for v in metrics.values()):
            raise RuntimeError("non-finite canonical metrics")


def train_job(model, short, gpu, smoke=False):
    yolo = model == "yolo26_effv2s"
    config = ("yolo26_effv2s_pro6000_2gpu_e16.yaml" if yolo else
              f"{model}_smoke_pro6000.yaml" if smoke else f"{model}_pro6000_e16.yaml")
    output = f"{SMOKE if smoke else FORMAL}/{model}"
    return {"id": short + ("_smoke" if smoke else "_train"), "kind": "train", "gpu": gpu,
            "epochs": 1 if smoke else 16, "config": f"vision_experiments/{config}",
            "output": output, "history": output + ("/results.csv" if yolo else "/metrics.jsonl"),
            "weights": output + ("/weights" if yolo else ""),
            "args": ["tools/train_yolo_l20.py" if yolo else "tools/train_simplegrid_l20.py",
                     "--config", f"vision_experiments/{config}", "--device", "0,1" if yolo else "cuda:0"]}


def val_job(model, short, gpu):
    yolo = model == "yolo26_effv2s"
    output = f"{FORMAL}/{model}/validation_coco"
    args = ["tools/evaluate_yolo_coco.py" if yolo else "tools/evaluate_simplegrid_coco.py",
            "--manifest", "UA-DETRAC/derived/manifests/val.jsonl", "--checkpoint",
            f"{FORMAL}/{model}/" + ("weights/" if yolo else "") + "best.pt",
            "--output-dir", output, "--device", "0" if yolo else "cuda:0"]
    args += ["--model-id", model] if yolo else ["--detector-file", f"vision_models/{model}.py", "--class-name",
                                                  "VGG19SimpleGridDetector" if short == "v1" else "ResNet50SimpleGridDetector"]
    return {"id": short + "_val", "kind": "val", "gpu": gpu, "output": output, "args": args}


def phases():
    return [[train_job("yolo26_effv2s", "v5", "0,1")],
            [val_job("yolo26_effv2s", "v5", "0")],
            [train_job("vgg19_simplegrid", "v1", "0", True), train_job("resnet50_simplegrid", "v2", "1", True)],
            [train_job("vgg19_simplegrid", "v1", "0"), train_job("resnet50_simplegrid", "v2", "1")],
            [val_job("vgg19_simplegrid", "v1", "0"), val_job("resnet50_simplegrid", "v2", "1")]]


def ensure_free_gpu():
    output = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True)
    if any(line.strip().isdigit() for line in output.splitlines()):
        raise RuntimeError(f"competing GPU process; refusing launch: {output.strip()}")


def run_phase(jobs):
    ensure_free_gpu()
    STATE["status"] = "running"
    STATE["active"] = []
    for job in jobs:
        if (ROOT / job["output"]).exists():
            raise RuntimeError(f"refusing to overwrite existing run: {job['output']}")
        env = os.environ | {"CUDA_VISIBLE_DEVICES": job["gpu"], "YOLO_CONFIG_DIR": str(ROOT / ".ultralytics"),
                           "YOLO_OFFLINE": "1", "HF_HUB_OFFLINE": "1", "ALDPM_SKIP_AMP_CHECK": "1",
                           "PYTHONUNBUFFERED": "1", "NCCL_DEBUG": "WARN"}
        logpath = QUEUE / (job["id"] + ".log")
        with logpath.open("x") as log:
            proc = subprocess.Popen([sys.executable, *job["args"]], cwd=ROOT, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    start_new_session=True)
        record = job | {"pid": proc.pid, "started_at": stamp(), "log": str(logpath)}
        record["source"] = SOURCES[job["id"].split("_")[0]]
        if "config" in job:
            record["config_sha256"] = hashlib.sha256((ROOT / job["config"]).read_bytes()).hexdigest()
        LIVE.append((proc, record))
        STATE["active"].append(record)
        save_state()
    while LIVE:
        for proc, record in list(LIVE):
            code = proc.poll()
            if code is None:
                if record["kind"] == "train":
                    record["epochs_completed"] = len(history(record))
                    output = ROOT / record["output"]
                    if output.is_dir() and not (output / "queue_job_metadata.json").exists():
                        (output / "queue_job_metadata.json").write_text(json.dumps(record, indent=2))
                continue
            if code != 0:
                raise RuntimeError(f"{record['id']} exited {code}; see {record['log']}")
            verify(record)
            record.update(exit_code=code, finished_at=stamp())
            if record["kind"] == "train":
                record["epochs_completed"] = record["epochs"]
            (ROOT / record["output"] / "queue_job_metadata.json").write_text(json.dumps(record, indent=2))
            LIVE.remove((proc, record))
            STATE["active"].remove(record)
            STATE["completed"].append(record)
        save_state()
        if LIVE:
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    plan = phases()
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    QUEUE.mkdir(parents=True, exist_ok=True)
    with (QUEUE / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (QUEUE / "state.json").exists():
            raise RuntimeError("queue state already exists; manual audit required, no automatic restart")
        try:
            def interrupted(signum, frame):
                raise RuntimeError(f"queue interrupted by signal {signum}")
            signal.signal(signal.SIGTERM, interrupted)
            rc = (ROOT / "runs/v5_smoke_b128_20260830.exit").read_text().strip()
            if rc != "0":
                raise RuntimeError(f"V5 batch128 smoke has not passed: exit={rc}")
            smoke = {"kind": "train", "epochs": 1,
                     "history": "runs/smoke_pro6000_20260830_b128/yolo26_effv2s/results.csv",
                     "weights": "runs/smoke_pro6000_20260830_b128/yolo26_effv2s/weights"}
            verify(smoke)
            expected = "51cb306e6eb1d02da75d5b2ab13dbf216368923c9c984710e1d894b3f723d749"
            if hashlib.sha256((ROOT / "UA-DETRAC/derived/split.json").read_bytes()).hexdigest() != expected:
                raise RuntimeError("dataset split fingerprint changed")
            for name, expected_hash in WEIGHTS.items():
                with (ROOT / "pretrained_weights" / name).open("rb") as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected_hash:
                    raise RuntimeError(f"pretrained weight hash mismatch: {name}")
            if shutil.disk_usage(ROOT).free < 20 * 1024**3:
                raise RuntimeError("less than 20 GiB free; refusing multi-experiment checkpoint queue")
            STATE["provenance"] = {"sources": SOURCES, "weights_sha256": WEIGHTS,
                                   "packages": {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "ultralytics")},
                                   "gpu": subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total", "--format=csv"], text=True)}
            STATE.update(started_at=stamp(), pid=os.getpid(), plan=plan)
            save_state()
            for jobs in plan:
                run_phase(jobs)
            STATE["status"] = "complete"
        except BaseException as exc:
            STATE.update(status="failed", error=str(exc))
            for proc, record in LIVE:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
            for proc, record in LIVE:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                record["exit_code"] = proc.poll()
            save_state()
            raise
        save_state()


if __name__ == "__main__":
    main()
