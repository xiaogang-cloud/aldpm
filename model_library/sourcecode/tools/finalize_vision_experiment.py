#!/usr/bin/env python3
"""Diagnose one training log and fill its rows in the vision experiment record."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENTS = ("V1", "V2", "V3", "V4", "V5")


def _number(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _sum_matching(row: dict[str, Any], required: Iterable[str]) -> Optional[float]:
    values = [
        number
        for key, value in row.items()
        if all(token in key.strip().lower() for token in required)
        for number in [_number(value)]
        if number is not None
    ]
    return sum(values) if values else None


def _first_matching(row: dict[str, Any], candidates: Iterable[str]) -> Optional[float]:
    normalized = {key.strip().lower(): value for key, value in row.items()}
    for candidate in candidates:
        for key, value in normalized.items():
            if candidate in key:
                number = _number(value)
                if number is not None:
                    return number
    return None


def load_history(path: Path) -> list[dict[str, Optional[float]]]:
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            raw_rows = list(csv.DictReader(handle))
    else:
        raw_rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(value, dict) and "epoch" in value:
                    raw_rows.append(value)

    history: list[dict[str, Optional[float]]] = []
    for index, row in enumerate(raw_rows):
        epoch = _number(row.get("epoch"))
        train_loss = _number(row.get("train_loss"))
        val_loss = _number(row.get("val_loss"))
        if train_loss is None:
            train_loss = _sum_matching(row, ("train/", "loss"))
        if val_loss is None:
            val_loss = _sum_matching(row, ("val/", "loss"))
        validation_score = _first_matching(
            row,
            ("metrics/map50-95", "map50-95", "fitness"),
        )
        history.append(
            {
                "epoch": epoch if epoch is not None else float(index),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "validation_score": validation_score,
            }
        )
    if not history:
        raise RuntimeError(f"no epoch records found in {path}")
    return history


def _series(history: list[dict[str, Optional[float]]], key: str) -> list[float]:
    return [float(row[key]) for row in history if row[key] is not None]


def _tail_change(values: list[float], window: int) -> Optional[float]:
    if len(values) < 4:
        return None
    tail = values[-min(window, len(values)) :]
    midpoint = max(1, len(tail) // 2)
    early = mean(tail[:midpoint])
    late = mean(tail[midpoint:])
    return (late - early) / max(abs(early), 1e-12)


def diagnose(history: list[dict[str, Optional[float]]], planned_epochs: int) -> dict[str, Any]:
    train = _series(history, "train_loss")
    validation = _series(history, "val_loss")
    scores = _series(history, "validation_score")
    window = max(5, math.ceil(len(history) * 0.2))
    train_change = _tail_change(train, window)
    validation_change = _tail_change(validation, window)
    score_change = _tail_change(scores, window)

    if scores:
        candidates = [
            (float(row["validation_score"]), int(float(row["epoch"])))
            for row in history
            if row["validation_score"] is not None
        ]
        best_value, best_epoch = max(candidates)
        selection_metric = "mAP50-95/fitness"
    elif validation:
        candidates = [
            (float(row["val_loss"]), int(float(row["epoch"])))
            for row in history
            if row["val_loss"] is not None
        ]
        best_value, best_epoch = min(candidates)
        selection_metric = "val_loss"
    else:
        best_value, best_epoch, selection_metric = float("nan"), -1, "unavailable"

    overfit = train_change is not None and train_change <= -0.03 and (
        (validation_change is not None and validation_change >= 0.03)
        or (score_change is not None and score_change <= -0.01)
    )
    still_improving = train_change is not None and train_change <= -0.03 and (
        (validation_change is not None and validation_change <= -0.02)
        or (score_change is not None and score_change >= 0.01)
    )
    reached_limit = len(history) >= planned_epochs
    if overfit:
        signal = "疑似过拟合"
    elif reached_limit and still_improving:
        signal = "疑似欠拟合或尚未收敛"
    else:
        signal = "未见明确过拟合或欠拟合信号"

    def percent(value: Optional[float]) -> str:
        return "NA" if value is None else f"{value * 100:+.2f}%"

    return {
        "epochs_observed": len(history),
        "planned_epochs": planned_epochs,
        "best_epoch": best_epoch,
        "best_selection_metric": selection_metric,
        "best_selection_value": best_value,
        "tail_window_epochs": min(window, len(history)),
        "tail_train_loss_change": train_change,
        "tail_validation_loss_change": validation_change,
        "tail_validation_score_change": score_change,
        "signal": signal,
        "evidence": (
            f"末段train loss {percent(train_change)}；"
            f"val loss {percent(validation_change)}；"
            f"validation score {percent(score_change)}"
        ),
        "method": "trend heuristic; signals require human confirmation and cross-model context",
    }


def evaluator_commit() -> str:
    result = subprocess.run(
        ["git", "log", "-1", "--format=%h", "--", "model_library/sourcecode/vision_eval/coco_detection.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _replace_table_row(
    text: str,
    *,
    heading: str,
    experiment: str,
    replacement: str,
) -> str:
    start = text.index(heading)
    next_heading = text.find("\n## ", start + len(heading))
    end = len(text) if next_heading == -1 else next_heading
    section = text[start:end]
    lines = section.splitlines()
    matches = [index for index, line in enumerate(lines) if f"| {experiment} |" in line]
    if len(matches) != 1:
        raise RuntimeError(f"expected one {experiment} row under {heading}, found {len(matches)}")
    lines[matches[0]] = replacement
    return text[:start] + "\n".join(lines) + text[end:]


def update_record(
    record_path: Path,
    *,
    experiment: str,
    run_id: str,
    metrics: dict[str, Any],
    metrics_path: Path,
    training_log: Path,
    diagnostics: dict[str, Any],
) -> None:
    text = record_path.read_text(encoding="utf-8")
    epochs = diagnostics["epochs_observed"]
    best_epoch = diagnostics["best_epoch"]
    training_row = next(
        line
        for line in text[text.index("## 5. 正式训练记录") :].splitlines()
        if f"| {experiment} |" in line
    )
    cells = [cell.strip() for cell in training_row.strip().strip("|").split("|")]
    cells[0] = run_id
    cells[-1] = f"完成；{epochs} epochs；best epoch {best_epoch}；{diagnostics['signal']}"
    text = _replace_table_row(
        text,
        heading="## 5. 正式训练记录",
        experiment=experiment,
        replacement="| " + " | ".join(cells) + " |",
    )

    metric_values = [
        metrics["AP50_95"],
        metrics["AP50"],
        metrics["AP75"],
        metrics["AP_small"],
        metrics["AP_medium"],
        metrics["AP_large"],
        metrics.get("AR_max100", metrics.get("AR100")),
    ]
    eval_section = text.split("## 6. 统一 validation 评估记录", 1)[1].split("\n## ", 1)[0]
    old_row = next(line for line in eval_section.splitlines() if f"| {experiment} |" in line)
    old_cells = [cell.strip() for cell in old_row.strip().strip("|").split("|")]
    checkpoint = old_cells[3] if len(old_cells) == 16 and old_cells[0].strip("`") == run_id else "—（需核对checkpoint）"
    counts = [f"{int(metrics[key]):,}" if key in metrics else "—" for key in ("images", "ground_truth_boxes", "detections")]
    evaluation_row = "| " + " | ".join(
        [run_id, experiment, "val", checkpoint, evaluator_commit()] + counts
        + [f"{float(value):.6f}" for value in metric_values]
        + [str(metrics_path.parent) + "/"]
    ) + " |"
    text = _replace_table_row(
        text,
        heading="## 6. 统一 validation 评估记录",
        experiment=experiment,
        replacement=evaluation_row,
    )

    diagnostic_row = "| " + " | ".join(
        [
            run_id,
            experiment,
            str(training_log),
            str(epochs),
            str(best_epoch),
            diagnostics["signal"],
            diagnostics["evidence"],
        ]
    ) + " |"
    text = _replace_table_row(
        text,
        heading="## 7. 训练曲线诊断记录",
        experiment=experiment,
        replacement=diagnostic_row,
    )
    record_path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--training-log", type=Path, required=True)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--planned-epochs", type=int, default=100)
    parser.add_argument("--record", type=Path, default=ROOT / "docs" / "training" / "experiment_records.md")
    parser.add_argument("--analysis-output", type=Path, default=None)
    parser.add_argument("--update-record", action="store_true")
    args = parser.parse_args()

    history = load_history(args.training_log)
    diagnostics = diagnose(history, args.planned_epochs)
    metrics = json.loads(args.metrics_json.read_text(encoding="utf-8"))
    output = args.analysis_output or args.metrics_json.parent / "training_diagnostics.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.update_record:
        update_record(
            args.record,
            experiment=args.experiment,
            run_id=args.run_id,
            metrics=metrics,
            metrics_path=args.metrics_json,
            training_log=args.training_log,
            diagnostics=diagnostics,
        )
    print(json.dumps(diagnostics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
