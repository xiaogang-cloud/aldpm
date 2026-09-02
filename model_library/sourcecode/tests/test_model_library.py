"""Repository/CLI contract checks; no training, downloads, or GPU required."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest

from model_library.data_contract import manifest_summary
from model_library.runtime import checkpoint_path, validation_command, VAL_CONTRACT

ROOT = Path(__file__).resolve().parents[3]
FOLDERS = sorted((ROOT / "model_library/runtime/models").glob("v*/manifest.json"))
assert len(FOLDERS) == 5


@pytest.mark.parametrize("manifest", FOLDERS, ids=lambda p: p.parent.name)
def test_complete_code_and_exact_result_mapping(manifest):
    data = json.loads(manifest.read_text())
    folder = manifest.parent
    for name in ("model.py", "train.py", "infer.py", "validate.py"):
        assert (ROOT / "model_library/sourcecode" / folder.name / name).is_file()
    assert (ROOT / "model_library/runtime/configs" / folder.name / "train.yaml").is_file()
    assert data["weight_type"] == "original_trained_checkpoint_unpruned_unquantized"
    assert data["checkpoint"] == "weights/original.pt"
    if not (folder / "validation/metrics.json").is_file():
        pytest.skip("Original evaluation artifacts are local-only; source contract checked above")
    metrics = json.loads((folder / "validation/metrics.json").read_text())
    assert metrics == data["metrics"]
    assert metrics["images"] == 16473 and metrics["ground_truth_boxes"] == 121644
    rows = (ROOT / "docs/training/experiment_records.md").read_text().split("## 6.", 1)[1].split("## 7.", 1)[0]
    row = next(r for r in rows.splitlines() if f'| {data["id"]} |' in r)
    cells = [v.strip() for v in row.strip("|").split("|")]
    assert len(cells) == 16
    for i, key in enumerate(("AP50_95", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR_max100"), 8):
        assert cells[i] == f"{metrics[key]:.6f}"


@pytest.mark.parametrize("manifest", FOLDERS, ids=lambda p: p.parent.name)
@pytest.mark.parametrize("entry", ["infer", "validate", "train"])
def test_entry_help_without_loading_framework(manifest, entry):
    result = subprocess.run([sys.executable, str(ROOT / "model_library/sourcecode" / manifest.parent.name / f"{entry}.py"), "--help"],
                            cwd="/private/tmp", capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--device" in result.stdout


@pytest.mark.parametrize("manifest", FOLDERS, ids=lambda p: p.parent.name)
def test_fixed_canonical_command(manifest):
    data = json.loads(manifest.read_text())
    cmd = validation_command(manifest.parent, Path("weight.pt"), Path("val.jsonl"), Path("new-output"), "cuda:0")
    assert Path(cmd[1]).is_file()
    assert Path(cmd[1]).parent == ROOT / "model_library/sourcecode/tools"
    assert "--limit" not in cmd
    assert cmd[cmd.index("--manifest") + 1] == "val.jsonl"
    if data["id"] not in ("V1", "V2"):
        assert cmd[cmd.index("--model-id") + 1] == data["model_id"]
        assert cmd[cmd.index("--score-threshold") + 1] == "0.001"
        assert cmd[cmd.index("--max-detections") + 1] == "100"


def test_partial_is_never_loaded_as_original(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"checkpoint": "original.pt", "checkpoint_sha256": "not-a-real-hash"}))
    (tmp_path / "original.pt.partial").write_bytes(b"partial")
    with pytest.raises(FileNotFoundError):
        checkpoint_path(tmp_path)
    (tmp_path / "original.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        checkpoint_path(tmp_path)


def test_val_fingerprint_ignores_host_prefix_only(tmp_path):
    row = dict(sequence="seq", file_name="image.jpg", image_path="/host/a/seq/image.jpg",
               label_path="/host/a/labels/image.txt", boxes=[[1, 2, 3, 4]], ignored=[[0, 0, 1, 1]], width=10, height=10)
    path = tmp_path / "val.jsonl"
    path.write_text(json.dumps(row) + "\n")
    before = manifest_summary(path)
    row["image_path"] = "/other/host/seq/image.jpg"
    row["label_path"] = "/other/labels/image.txt"
    path.write_text(json.dumps(row) + "\n")
    assert manifest_summary(path) == before
    row["ignored"] = []
    path.write_text(json.dumps(row) + "\n")
    assert manifest_summary(path) != before


def test_local_val_matches_audited_server_contract():
    path = ROOT / "datasets/UA-DETRAC/derived/manifests/val.jsonl"
    if not path.exists():
        pytest.skip("dataset is an external artifact")
    assert manifest_summary(path) == VAL_CONTRACT


def test_root_vision_packages_have_been_removed():
    for name in ("vision_models", "vision_data", "vision_eval", "vision_training", "pretrained_weights"):
        assert not (ROOT / name).exists()


@pytest.mark.parametrize("manifest", FOLDERS, ids=lambda p: p.parent.name)
def test_training_dispatch_uses_moved_script(manifest, monkeypatch, tmp_path):
    import yaml
    from model_library import runtime
    recipe = yaml.safe_load((ROOT / "model_library/runtime/configs" / manifest.parent.name / "train.yaml").read_text())
    recipe["training"]["output_dir"] = str(tmp_path / "new-ssd-run")
    recipe["training"]["output_root"] = str(tmp_path / "new-yolo-run")
    config = tmp_path / "train.yaml"
    config.write_text(yaml.safe_dump(recipe))
    monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config), "--device", "0"])
    calls = []
    monkeypatch.setattr(runtime.subprocess, "run", lambda cmd, **kwargs: calls.append(cmd))
    runtime.train_main(manifest.parent)
    assert len(calls) == 1
    script = Path(calls[0][1])
    assert script.is_file() and script.parent == ROOT / "model_library/sourcecode/tools"


def test_legacy_pickle_global_resolves_inside_library():
    import pickle
    from model_library.compat import register_legacy_checkpoint_modules
    from model_library.vision_training.pretrained import InputNormalize
    register_legacy_checkpoint_modules("yolo26_native")
    assert pickle.loads(b"cvision_training.pretrained\nInputNormalize\n.") is InputNormalize


def test_pretrained_mappings_and_portable_recipes():
    import yaml
    lock = json.loads((ROOT / "model_library/pretrained_weights/pretrained_weights.lock.json").read_text())
    locked = {f["filename"]: f for f in lock["files"]}
    for manifest in FOLDERS:
        folder = manifest.parent
        recipe = yaml.safe_load((ROOT / "model_library/runtime/configs" / folder.name / "train.yaml").read_text())
        assert "model_library/pretrained_weights/" in (ROOT / "model_library/runtime/configs" / folder.name / "train.yaml").read_text()
        if recipe["family"] == "classic_ssd":
            path = recipe["model"]["pretrained_weights"]
        else:
            t = recipe["training"]
            path = t.get("pretrained_checkpoint", t.get("pretrained_backbone_path"))
        assert Path(path).name in locked
        metadata = folder / "weights/pretrained.json"
        if metadata.is_file():
            item = json.loads(metadata.read_text())
            assert Path(path).name == item["filename"]
            assert item["sha256"] == locked[item["filename"]]["sha256"]
