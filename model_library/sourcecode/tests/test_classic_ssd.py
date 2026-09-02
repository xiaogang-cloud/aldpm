from copy import deepcopy
import gc
import json
from pathlib import Path
import sys

import pytest
import torch
import yaml
from PIL import Image
from torchvision.ops import box_iou

from model_library.vision_data.ssd_manifest import SSDManifestDataset, detection_collate
from model_library.vision_eval.ssd import load_checkpoint
from model_library.vision_models.classic_ssd import ARCHITECTURE_REVISION, ClassicSSDDetector, build_from_config
from model_library.tools.train_ssd import check_resume, main as train_main

ROOT = Path(__file__).resolve().parents[3]
torch.set_num_threads(2)


def config_for(model_id):
    folder = "v1_vgg19_ssd" if model_id == "vgg19_ssd" else "v2_resnet50_ssd"
    return yaml.safe_load((ROOT / "model_library/runtime/configs" / folder / "train.yaml").read_text())


@pytest.mark.parametrize("model_id,channels", [
    ("vgg19_ssd", [256, 512, 512]), ("resnet50_ssd", [512, 1024, 2048]),
])
def test_three_scales_multibox_and_same_old_cell(model_id, channels):
    model = build_from_config(config_for(model_id), initialize_backbone=False).eval()
    image = torch.rand(3, 416, 416)
    # Both centers (136,136), (152,152) map to old grid cell (4,4).
    target = {"boxes": torch.tensor([[130., 130., 142., 142.], [146., 146., 158., 158.]]),
              "labels": torch.ones(2, dtype=torch.int64)}
    with torch.no_grad():
        images, targets = model.detector.transform([image], [target])
        features = list(model.detector.backbone(images.tensors).values())
        assert [list(f.shape[1:]) for f in features] == [
            [channels[0], 52, 52], [channels[1], 26, 26], [channels[2], 13, 13]]
        raw = model.detector.head(features)
        assert raw["bbox_regression"].shape == (1, 14196, 4)
        assert raw["cls_logits"].shape == (1, 14196, 2)
        anchors = model.detector.anchor_generator(images, features)[0]
        matches = model.detector.proposal_matcher(box_iou(targets[0]["boxes"], anchors))
        assert (matches == 0).any() and (matches == 1).any()
    del model
    gc.collect()


@pytest.mark.parametrize("model_id", ["vgg19_ssd", "resnet50_ssd"])
def test_backward_eval_loss_bn_and_checkpoint_roundtrip(model_id, tmp_path):
    config = config_for(model_id)
    config["input_size"] = [64, 64]  # full-resolution shape/matching tested above
    model = build_from_config(config, initialize_backbone=False).train()
    images = [torch.rand(3, 72, 96), torch.rand(3, 80, 64)]
    targets = [
        {"boxes": torch.tensor([[8., 9., 30., 35.], [32., 10., 58., 40.]]),
         "labels": torch.ones(2, dtype=torch.int64)},
        {"boxes": torch.empty(0, 4), "labels": torch.empty(0, dtype=torch.int64)},
    ]
    loss = sum(model(images, targets).values())
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert next(model.detector.backbone.parameters()).grad.abs().sum() > 0
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    model.eval()
    bn_before = {key: value.clone() for key, value in model.named_buffers()
                 if "running_" in key or "num_batches_tracked" in key}
    with torch.no_grad():
        assert all(torch.isfinite(v) for v in model.loss_dict(images, targets).values())
        assert all(torch.isfinite(v) for v in model.loss_dict([images[1]], [targets[1]]).values())
        expected = model(images)
    assert not model.detector.training
    for key, value in model.named_buffers():
        if key in bn_before:
            assert torch.equal(value, bn_before[key])
    for prediction, image in zip(expected, images):
        boxes = prediction["boxes"]
        assert len(boxes) <= 100 and torch.isfinite(boxes).all()
        assert (boxes[:, 0::2] >= 0).all() and (boxes[:, 0::2] <= image.shape[2]).all()
        assert (boxes[:, 1::2] >= 0).all() and (boxes[:, 1::2] <= image.shape[1]).all()
        assert (prediction["labels"] == 1).all()
    path = tmp_path / "model.pt"
    torch.save(dict(config=config, model_id=model_id, architecture_revision=ARCHITECTURE_REVISION,
                    model_state_dict=model.state_dict()), path)
    del optimizer, model
    gc.collect()
    restored, _ = load_checkpoint(path)
    with torch.no_grad():
        actual = restored(images)
    for a, b in zip(actual, expected):
        for key in a:
            torch.testing.assert_close(a[key], b[key])
    del restored
    gc.collect()


def test_manifest_keeps_all_boxes_flip_empty_and_variable_sizes(tmp_path):
    records = []
    for index, (width, height) in enumerate([(416, 416), (80, 60)]):
        path = tmp_path / f"{index}.jpg"
        Image.new("RGB", (width, height)).save(path)
        records.append(dict(image_path=str(path), width=width, height=height,
                            boxes=[[130, 130, 142, 142], [146, 146, 158, 158]] if index == 0 else [],
                            labels=[1, 2] if index == 0 else [],
                            ignored=[], sequence="test", file_name=path.name))
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("\n".join(json.dumps(r) for r in records))
    dataset = SSDManifestDataset(manifest, training=True, horizontal_flip_probability=1)
    image, target = dataset[0]
    assert image.shape == (3, 416, 416) and 0 <= image.min() <= image.max() <= 1
    torch.testing.assert_close(target["boxes"],
                               torch.tensor([[274., 130., 286., 142.], [258., 146., 270., 158.]]))
    assert target["labels"].tolist() == [1, 2]
    assert dataset[1][1]["boxes"].shape == (0, 4)
    images, targets = detection_collate([dataset[0], dataset[1]])
    assert len(images) == len(targets) == 2 and images[1].shape == (3, 60, 80)


def test_two_foreground_classes_build_three_class_multibox_head():
    config = config_for("vgg19_ssd")
    config["input_size"] = [64, 64]
    config["dataset"]["class_names"] = ["car", "other_motor_vehicle"]
    model = build_from_config(config, initialize_backbone=False).eval()
    with torch.no_grad():
        images, _ = model.detector.transform([torch.rand(3, 64, 64)])
        features = list(model.detector.backbone(images.tensors).values())
        raw = model.detector.head(features)
    assert raw["cls_logits"].shape[-1] == 3  # background + two foreground classes


def test_reject_legacy_checkpoint_and_changed_resume_contract(tmp_path):
    path = tmp_path / "old.pt"
    torch.save(dict(model_id="vgg19_simplegrid", model_state_dict={}), path)
    with pytest.raises(ValueError, match="SimpleGrid"):
        load_checkpoint(path)
    config = config_for("vgg19_ssd")
    checkpoint = dict(config=config, provenance={"data": "abc"}, model_id=config["model_id"],
                      architecture_revision=ARCHITECTURE_REVISION)
    check_resume(checkpoint, config, {"data": "abc"})
    changed = deepcopy(config)
    changed["detection_head"]["anchor_scales"][0] = 0.05
    with pytest.raises(ValueError, match="unchanged"):
        check_resume(checkpoint, changed, {"data": "abc"})
    with pytest.raises(ValueError, match="unchanged"):
        check_resume(checkpoint, config, {"data": "changed"})


def test_invalid_model_and_input():
    with pytest.raises(ValueError, match="divisible"):
        ClassicSSDDetector("vgg19_ssd", image_size=415)
    with pytest.raises(ValueError, match="unsupported"):
        ClassicSSDDetector("unknown")


def test_trainer_epoch_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    """Exercise real CLI, uneven accumulation, RNG restore and optimizer resume."""
    data = tmp_path / "data" / "manifests"
    data.mkdir(parents=True)
    records = []
    for index in range(3):
        path = tmp_path / f"image{index}.png"
        Image.new("RGB", (80, 64), color=(80 + index * 20, 120, 40)).save(path)
        records.append(dict(image_path=str(path), width=80, height=64,
                            boxes=[[10, 10, 35, 40]], ignored=[],
                            sequence="smoke", file_name=path.name))
    for split in ("train", "val"):
        (data / f"{split}.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    config = config_for("resnet50_ssd")
    config["input_size"] = [64, 64]
    config["model"]["imagenet_pretrained"] = False
    config["dataset"]["derived_root"] = str(data.parent)
    output = tmp_path / "run"
    config["training"].update(epochs=2, batch_size=2, gradient_accumulation=2,
                              workers=0, warmup_epochs=0, save_period=1, output_dir=str(output))
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    command = ["train_ssd.py", "--config", str(config_path), "--device", "cpu"]
    def run_cli(arguments):
        monkeypatch.setattr(sys, "argv", arguments)
        train_main()

    run_cli(command)
    expected = torch.load(output / "last.pt", weights_only=True)
    log = output / "metrics.jsonl"
    log.write_text(log.read_text().splitlines()[0] + "\n")
    run_cli(command + ["--resume", str(output / "epoch_001.pt")])
    actual = torch.load(output / "last.pt", weights_only=True)
    assert actual["epoch"] == expected["epoch"] == 1
    assert actual["best_val_loss"] == expected["best_val_loss"]
    for key, tensor in expected["model_state_dict"].items():
        torch.testing.assert_close(actual["model_state_dict"][key], tensor, rtol=0, atol=0)
