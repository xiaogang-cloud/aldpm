"""Integrity checks against real YOLO weights; no COCO accuracy claims."""
import copy
import json
from pathlib import Path

import torch
import torch_pruning as tp
import pytest

from model_library.pruning.local import RawDetector, convolutions, profile, macs, graph_for, taylor_scores, assert_finite
from model_library.pruning.yolo_v2 import shape_signature
from model_library.pruning.yolo_v3 import fingerprint, quality, probe_accept, load_original
from model_library.pruning.yolo_v3_search import proposal, choose_spread
from model_library.pruning.yolo_v3_channel_audit import audit_channels

ROOT = Path(__file__).resolve().parents[3]


def test_rejects_collapsed_quality():
    assert not quality({"AP50_95": 0, "AR_max100": .4})
    assert not quality({"AP50_95": .2, "AR_max100": .001})
    assert quality({"AP50_95": .1, "AR_max100": .2})
    base = {"AP50_95": .8, "AR_max100": .9}
    assert not probe_accept(base, {"AP50_95": .6, "AR_max100": .8}, base)[0]


def test_spread_is_distinct_and_cost_ordered():
    rows = [{"macs": 100 - i, "probe": {"AP50_95": .8 - i / 50}} for i in range(20)]
    selected = choose_spread(rows + rows, 9, 100, .8)
    assert len(selected) == len({r["macs"] for r in selected}) == 9
    assert [r["macs"] for r in selected] == sorted([r["macs"] for r in selected], reverse=True)
    assert selected[0]["macs"] == 100 and selected[-1]["macs"] == 81


@pytest.mark.parametrize("family_index", [0, 1, 2])
def test_real_raw_proposal_and_replay(family_index):
    torch.set_num_threads(2)
    p = ROOT / "model_library/pruning_models_final_20260831"
    if not (p / "manifest.json").is_file() or not (ROOT / "datasets/UA-DETRAC/derived/manifests/train.jsonl").is_file():
        pytest.skip("Real weight/data integration check requires local experiment artifacts")
    originals = [r for r in json.loads((p / "manifest.json").read_text())["models"]
                 if r["model_id"].startswith("yolo26_") and r["level"] == 0]
    assert len(originals) == 3
    row = originals[family_index]
    record = dict(model_id=row["model_id"], copy=row["checkpoint"]["path"],
                  checkpoint_sha256=row["checkpoint"]["sha256"])
    view = RawDetector(load_original(p, record, "cpu"), record["model_id"]).eval().requires_grad_(True)
    before = fingerprint(view.network)
    rows = [json.loads(next((ROOT / "datasets/UA-DETRAC/derived/manifests/train.jsonl").open()))]
    scores, losses = taylor_scores(view, rows, "cpu", 64)
    assert losses and fingerprint(view.network) == before
    if hasattr(view.network, "criterion"):
        del view.network.criterion
    names = {m: n for n, m in view.named_modules()}
    named_scores = {names[m]: s for m, s in scores.items()}
    widths = {n: m.out_channels for n, m in convolutions(view).items()}
    example = torch.rand(1, 3, 64, 64)
    spatial, excluded = profile(view, example)
    base = macs(view, spatial, excluded)
    trial, ops, actual = proposal(view, example, named_scores, widths, {n: .2 for n in widths}, int(base * .005))
    assert ops and 0 < base - actual <= int(base * .005)
    assert fingerprint(view.network) == before
    assert shape_signature(view.network.model[-1]) == shape_signature(trial.network.model[-1])
    rebuilt = copy.deepcopy(view)
    for op in ops:
        g = graph_for(rebuilt, example)
        g.get_pruning_group(dict(rebuilt.named_modules())[op["root"]], tp.prune_conv_out_channels, idxs=op["indices"]).prune()
    assert fingerprint(rebuilt.network) == fingerprint(trial.network)
    audit = audit_channels(view, trial, ops)
    assert audit["all_convolution_weights_are_exact_original_slices"]
    with torch.no_grad():
        assert_finite(trial.network(example))
