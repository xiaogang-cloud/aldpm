from __future__ import annotations

from pathlib import Path

import model_library.tools.finalize_vision_experiment as finalizer
from model_library.tools.finalize_vision_experiment import diagnose


def _history(train, validation):
    return [
        {
            "epoch": float(index),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "validation_score": None,
        }
        for index, (train_loss, val_loss) in enumerate(zip(train, validation))
    ]


def test_diagnose_flags_diverging_validation_curve():
    result = diagnose(
        _history(
            [1.0, 0.9, 0.8, 0.7, 0.6, 0.50, 0.42, 0.34, 0.27, 0.20],
            [1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.57, 0.60, 0.64, 0.69],
        ),
        planned_epochs=100,
    )
    assert result["signal"] == "疑似过拟合"


def test_diagnose_flags_epoch_limit_while_both_curves_improve():
    result = diagnose(
        _history(
            [1.0 - index * 0.07 for index in range(10)],
            [1.2 - index * 0.06 for index in range(10)],
        ),
        planned_epochs=10,
    )
    assert result["signal"] == "疑似欠拟合或尚未收敛"


def test_update_record_writes_only_the_selected_experiment_rows(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[1] / "docs" / "training" / "experiment_records.md"
    record = tmp_path / "实验记录表.md"
    record.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(finalizer, "evaluator_commit", lambda: "abc1234")

    finalizer.update_record(
        record,
        experiment="V3",
        run_id="l20-v3-001",
        metrics={
            "AP50_95": 0.31,
            "AP50": 0.52,
            "AP75": 0.29,
            "AP_small": 0.11,
            "AP_medium": 0.33,
            "AP_large": 0.48,
            "AR_max100": 0.41,
        },
        metrics_path=Path("runs/l20-v3-001/metrics.json"),
        training_log=Path("runs/l20-v3-001/results.csv"),
        diagnostics={
            "epochs_observed": 37,
            "best_epoch": 29,
            "signal": "未见明确过拟合或欠拟合信号",
            "evidence": "末段趋势稳定",
        },
    )

    updated = record.read_text(encoding="utf-8")
    assert "| l20-v3-001 | V3 |" in updated
    row = next(line for line in updated.splitlines() if "| l20-v3-001 | V3 | val |" in line)
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert len(cells) == 16
    assert cells[4] == "abc1234"
    assert cells[8:10] == ["0.310000", "0.520000"]
    assert "| l20-v3-001 | V3 | runs/l20-v3-001/results.csv | 37 | 29 |" in updated
    original_v2 = [line for line in source.read_text().splitlines() if "| V2 |" in line]
    assert all(line in updated for line in original_v2)
