from __future__ import annotations

from tools.finalize_vision_experiment import diagnose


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
