#!/usr/bin/env python3
"""Write a pruning-ready marker only after a watched MIO-TCD trainer ends successfully."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[3]
SUPERVISION = Path("/root/autodl-tmp/aldpm_dataset2/runs/supervision")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def process_command(pid: int) -> str | None:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def matching_trainers(model_id: str) -> list[int]:
    matches = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        command = process_command(int(entry.name))
        if command and "train_yolo_l20.py" in command and model_id in command:
            matches.append(int(entry.name))
    return sorted(matches)


def result_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def configured_epochs(path: Path) -> int:
    values = re.findall(r"(?m)^\s{2}epochs:\s*([0-9]+)\s*(?:#.*)?$", path.read_text())
    if len(values) != 1 or int(values[0]) <= 0:
        raise ValueError("config must contain exactly one positive training.epochs value")
    return int(values[0])


def inspect_completion(model_id: str, config: Path, console: Path, run_dir: Path) -> dict:
    planned_epochs = configured_epochs(config)
    results = run_dir / "results.csv"
    best, last = run_dir / "weights/best.pt", run_dir / "weights/last.pt"
    rows = result_rows(results)
    observed_epochs = [int(float(row["epoch"])) for row in rows if row.get("epoch")]
    last_epoch = max(observed_epochs, default=0)
    text = console.read_text(errors="replace") if console.is_file() else ""
    start = text.rfind("Starting training for")
    terminal_segment = text[start:] if start >= 0 else text
    errors = [pattern for pattern in (
        "Traceback (most recent call last)", "CUDA out of memory", "ConnectionResetError",
        "non-finite", "Killed",
    ) if pattern in terminal_segment]
    normal_completion = last_epoch >= planned_epochs
    early_stopping = all(pattern in terminal_segment for pattern in (
        "EarlyStopping:", "Validating", "best.pt", "Results saved to",
    ))
    artifacts = best.is_file() and best.stat().st_size > 0 and last.is_file() and last.stat().st_size > 0
    success = artifacts and not errors and bool(rows) and (normal_completion or early_stopping)
    result = {
        "schema_version": 1, "model_id": model_id, "success": success,
        "planned_epochs": planned_epochs, "last_completed_epoch": last_epoch,
        "result_rows": len(rows), "normal_completion": normal_completion,
        "early_stopping_completion": early_stopping, "terminal_errors": errors,
        "artifacts_present": artifacts, "config": str(config), "console": str(console),
        "run_dir": str(run_dir), "inspected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if success:
        result.update({
            "best_checkpoint": str(best), "best_sha256": sha256(best), "best_bytes": best.stat().st_size,
            "last_checkpoint": str(last), "last_sha256": sha256(last), "last_bytes": last.stat().st_size,
            "results": str(results), "results_sha256": sha256(results),
            "training_completed": True, "ready_for_pruning": True,
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, choices=("yolo26_mnv4", "yolo26_effv2s"))
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--console", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--supervision", type=Path, default=SUPERVISION)
    parser.add_argument("--poll-seconds", type=int, default=30)
    args = parser.parse_args()
    initial = process_command(args.pid)
    if not initial or "train_yolo_l20.py" not in initial or args.model_id not in initial:
        parser.error("watched PID is not the requested live trainer")
    print(json.dumps({"status": "watching", "model_id": args.model_id, "pid": args.pid}), flush=True)
    while process_command(args.pid) is not None:
        time.sleep(args.poll_seconds)
    # Require two absent observations and reject a replacement trainer.
    time.sleep(min(args.poll_seconds, 30))
    replacements = matching_trainers(args.model_id)
    if replacements:
        result = {"schema_version": 1, "model_id": args.model_id, "success": False,
                  "reason": "replacement_trainer_detected", "replacement_pids": replacements,
                  "inspected_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    else:
        result = inspect_completion(args.model_id, args.config, args.console, args.run_dir)
    if result.get("success"):
        destination = args.supervision / f"{args.model_id}.ready_for_pruning.json"
    else:
        destination = args.supervision / f"{args.model_id}.completion_watch_failed.json"
    if destination.exists():
        existing = json.loads(destination.read_text())
        if existing != result:
            raise FileExistsError(f"refusing to replace existing completion evidence: {destination}")
    else:
        atomic_json(destination, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if result.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
