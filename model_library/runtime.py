"""Shared CLI plumbing; detector math and canonical evaluator stay unchanged."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VAL_CONTRACT = {"semantic_sha256": "6fca9eac57f74b8b98d56c1cfc58f50e01f85bce0154d85933460ac795b4a241",
                "images": 16473, "ground_truth_boxes": 121644}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def spec(folder):
    return json.loads((Path(folder) / "manifest.json").read_text())


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def checkpoint_path(folder, override=None):
    folder = Path(folder)
    data = spec(folder)
    path = resolve(override) if override else folder / data["checkpoint"]
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not complete: {path}. Run model_library/tools/sync_model_library.py after download; .partial is not usable.")
    if not override and sha256(path) != data["checkpoint_sha256"]:
        raise ValueError("Original checkpoint SHA-256 mismatch; refusing to load")
    return path


def load_yolo_checkpoint(folder, checkpoint):
    data = spec(folder)
    from model_library.compat import register_legacy_checkpoint_modules
    register_legacy_checkpoint_modules(data["model_id"])
    from ultralytics import YOLO
    module = importlib.import_module("model_library." + Path(folder).name + ".model")
    model = YOLO(str(checkpoint), task="detect")
    module.validate_contract(model)
    config = model.model.yaml
    if int(config.get("nc", -1)) != 1:
        raise ValueError("Expected a single-class vehicle checkpoint")
    expected = {"V4": "aldpm_mobilenetv4_conv_medium", "V5": "aldpm_efficientnet_v2_s"}.get(data["id"])
    if expected and expected not in json.dumps(config.get("backbone", [])):
        raise ValueError("YOLO backbone does not belong to this model directory")
    return model


def validation_command(folder, checkpoint, manifest, output_dir, device):
    data = spec(folder)
    ssd = data["id"] in ("V1", "V2")
    cmd = [sys.executable, str(ROOT / "model_library" / "tools" / ("evaluate_ssd_coco.py" if ssd else "evaluate_yolo_coco.py")),
           "--checkpoint", str(checkpoint), "--manifest", str(manifest),
           "--output-dir", str(output_dir), "--device", device]
    if not ssd:
        cmd += ["--model-id", data["model_id"], "--image-size", "640", "--score-threshold", "0.001",
                "--nms-iou", "0.5", "--ignore-ioa", "0.5", "--max-detections", "100"]
    return cmd


def validate_main(folder):
    parser = argparse.ArgumentParser(description="Full canonical validation on the fixed val split only (never test).")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--manifest", type=Path, default=ROOT / "UA-DETRAC/derived/manifests/val.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device.lower() == "cpu":
        parser.error("Full validation must use a GPU, not CPU.")
    manifest = resolve(args.manifest)
    from model_library.data_contract import manifest_summary
    if manifest.name != "val.jsonl" or manifest_summary(manifest) != VAL_CONTRACT:
        parser.error("Manifest differs from the recorded canonical val; do not substitute test or silently regenerate it.")
    output = resolve(args.output_dir)
    if output.exists() and any(output.iterdir()):
        parser.error("Output directory must be new or empty; preserve previous evaluation evidence.")
    checkpoint = checkpoint_path(folder, args.checkpoint)
    if spec(folder)["id"] in ("V1", "V2"):
        import torch
        metadata = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if metadata.get("model_id") != spec(folder)["model_id"]:
            parser.error("Checkpoint belongs to a different model.")
    elif args.checkpoint:
        # Default originals are hash-bound; explicitly supplied candidates also
        # need structural identity checks before launching a full evaluation.
        model = load_yolo_checkpoint(folder, checkpoint)
        del model
    subprocess.run(validation_command(folder, checkpoint, manifest, output, args.device), cwd=ROOT, check=True)


def train_main(folder):
    parser = argparse.ArgumentParser(description="Explicit training entry; defaults to recorded recipe with a new output location.")
    parser.add_argument("--config", type=Path, default=Path(folder) / "train.yaml")
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    if args.device.lower() == "cpu":
        parser.error("Formal training requires a GPU.")
    import yaml
    config = resolve(args.config)
    values = yaml.safe_load(config.read_text())
    data = spec(folder)
    if values["model_id"] != data["model_id"]:
        parser.error("Config model_id does not match this model directory.")
    ssd = data["id"] in ("V1", "V2")
    if ssd and "," in args.device:
        parser.error("V1/V2 trainer is single-device, not DDP.")
    training = values["training"]
    output = resolve(training["output_dir"] if ssd else training["output_root"]) / ("" if ssd else data["model_id"])
    if output.exists() and any(output.iterdir()):
        parser.error("Output already contains a run. Choose a new output in a copied config.")
    script = "train_ssd.py" if ssd else "train_yolo_l20.py"
    subprocess.run([sys.executable, str(ROOT / "model_library" / "tools" / script), "--config", str(config), "--device", args.device],
                   cwd=ROOT, check=True, env={**os.environ, "YOLO_OFFLINE": "1"})


def infer_main(folder):
    parser = argparse.ArgumentParser(description="Single-image inference; exports original-image xyxy boxes, scores and vehicle labels.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", required=True)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.score_threshold <= 1:
        parser.error("score threshold must be between 0 and 1")
    if args.output.exists():
        parser.error("Output exists; choose another filename.")
    import torch
    from PIL import Image
    data = spec(folder)
    checkpoint = checkpoint_path(folder, args.checkpoint)
    with Image.open(args.image) as loaded:
        image = loaded.convert("RGB")
    if data["id"] in ("V1", "V2"):
        from torchvision.transforms.functional import pil_to_tensor
        from model_library.vision_eval.ssd import load_checkpoint
        model, metadata = load_checkpoint(checkpoint, device=args.device)
        if metadata["model_id"] != data["model_id"]:
            parser.error("Checkpoint belongs to a different model.")
        with torch.inference_mode():
            pred = model([pil_to_tensor(image).float().div(255).to(args.device)])[0]
        keep = pred["scores"] >= args.score_threshold
        boxes, scores, labels = (pred[k][keep].detach().cpu().tolist() for k in ("boxes", "scores", "labels"))
    else:
        model = load_yolo_checkpoint(folder, checkpoint)
        result = model.predict(image, imgsz=640, conf=args.score_threshold, iou=0.5, max_det=100,
                               device=args.device, verbose=False)[0]
        if result.boxes is None:
            boxes, scores, labels = [], [], []
        else:
            if any(v != 0 for v in result.boxes.cls.tolist()):
                raise ValueError("Expected the one-class vehicle checkpoint")
            boxes = result.boxes.xyxy.cpu().tolist()
            scores = result.boxes.conf.cpu().tolist()
            labels = [1] * len(scores)
    payload = dict(model_id=data["model_id"], checkpoint=str(checkpoint), image=str(args.image),
                   width=image.width, height=image.height, coordinate_format="xyxy_original_pixels",
                   boxes=boxes, scores=scores, labels=labels, class_names={1: "vehicle"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")
    print(f"Saved {len(scores)} detections to {args.output}")
