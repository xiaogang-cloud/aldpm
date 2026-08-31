"""Verify deepest-first validation and fallback without launching GPU evaluation."""
import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from model_library.tools import run_yolo_v3 as runner


@pytest.mark.parametrize("deepest_fails", [False, True])
@pytest.mark.parametrize("concurrent", [False, True])
def test_lazy_full_val_and_fallback(tmp_path, monkeypatch, deepest_fails, concurrent):
    model_id = "yolo26_native"
    (tmp_path / "models").mkdir()
    original_path = tmp_path / "models/original.pt"
    original_path.write_bytes(b"original")
    record = {"model_id": model_id, "copy": "models/original.pt", "checkpoint_sha256": hashlib.sha256(b"original").hexdigest()}
    if concurrent:
        (tmp_path / "manifests").mkdir()
        (tmp_path / "manifests/full_val_execution_policy.json").write_text(json.dumps({
            "model_id": model_id, "validate_all_initial_nine": True, "concurrent_jobs": 4}))
    rows = [{"attempt": i, "macs": 1000 - i * 10, "parameters": 100 - i,
             "probe": {"AP50_95": .8 - i * .02}, "actual_macs_reduction": i / 100,
             "state_fingerprint": str(i), "operations_from_original": [{"attempt": i}]} for i in range(1, 21)]
    monkeypatch.setattr(runner, "search", lambda *a: {"accepted": rows, "base_macs": 1000,
                        "baseline_probe": {"AP50_95": .8}, "stop_reason": "user_requested_stop"})
    monkeypatch.setattr(runner, "load_original", lambda *a: torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1)))

    def replay(*args):
        return SimpleNamespace(network=SimpleNamespace(identity=str(args[2][0]["attempt"]))), None

    monkeypatch.setattr(runner, "replay", replay)
    monkeypatch.setattr(runner, "fingerprint", lambda n: n.identity)
    monkeypatch.setattr(runner, "latency", lambda n: {"median_ms": 1})
    monkeypatch.setattr(runner, "original_maps", lambda *a: {})

    def save(view, path, *args):
        path.write_bytes(view.network.identity.encode())
        return {"checkpoint_sha256": runner.sha256(path)}

    monkeypatch.setattr(runner, "save_candidate", save)
    evaluated = []

    def evaluate(portfolio, family, checkpoint, expected, tag, **kwargs):
        assert runner.sha256(checkpoint) == expected
        if tag.endswith("__p00"):
            return {"AP50_95": .7, "AR_max100": .8}
        if not evaluated:
            if not concurrent:
                assert tag.endswith("__c18")
            assert len(list(tmp_path.glob("experiments/*/candidates/*.pt"))) == (9 if concurrent else 1)
        evaluated.append(tag)
        failed = deepest_fails and tag.endswith("__c18")
        return {"AP50_95": .01 if failed else .3, "AR_max100": .1 if failed else .5}

    monkeypatch.setattr(runner, "evaluate", evaluate)
    summary = runner.family(tmp_path, record)
    assert summary["status"] == "complete" and len(summary["models"]) == 10
    if concurrent:
        assert 9 <= len(evaluated) <= 15
        report = json.loads((tmp_path / "experiments" / model_id / "requested_nine_full_val.json").read_text())
        assert len(report["requested_candidates"]) == 9
        assert all(model_id + "__" + tag in evaluated for tag in report["requested_candidates"])
    else:
        assert len(evaluated) == (10 if deepest_fails else 9)
    assert all(m["metrics"]["AP50_95"] >= .1 for m in summary["models"])
    if deepest_fails:
        assert all(m.get("source_candidate") != "c18" for m in summary["models"])
        assert len(summary["range_revisions"]) == 1
