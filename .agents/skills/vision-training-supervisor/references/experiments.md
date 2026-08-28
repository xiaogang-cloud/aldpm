# ALDPM five-experiment contract

| ID | Branch | Model | Config | Trainer | Epoch log |
|---|---|---|---|---|---|
| V1 | `codex/dev_vgg19_simp` | VGG-19 + SimpleGrid | `vision_experiments/vgg19_simp.yaml` | `tools/train_simplegrid_l20.py` | `runs/vision/vgg19_simplegrid/metrics.jsonl` |
| V2 | `codex/dev_resnet50_simp` | ResNet-50 + SimpleGrid | `vision_experiments/resnet50_simp.yaml` | `tools/train_simplegrid_l20.py` | `runs/vision/resnet50_simplegrid/metrics.jsonl` |
| V3 | `codex/dev_yolo26_native` | YOLO26m + Native | `vision_experiments/yolo26_native.yaml` | `tools/train_yolo_l20.py` | `runs/vision/yolo26_native/results.csv` |
| V4 | `codex/dev_yolo26_mnv4` | MobileNetV4 + YOLO26 | `vision_experiments/yolo26_mnv4.yaml` | `tools/train_yolo_l20.py` | `runs/vision/yolo26_mnv4/results.csv` |
| V5 | `codex/dev_yolo26_effv2s` | EfficientNetV2-S + YOLO26 | `vision_experiments/yolo26_effv2s.yaml` | `tools/train_yolo_l20.py` | `runs/vision/yolo26_effv2s/results.csv` |

The epoch-log paths above are the first-run defaults. If Ultralytics increments an existing run directory, use the actual `save_dir` printed by the trainer for monitoring, validation, and finalization; never assume the default path.

## Preflight

From the checked-out experiment branch:

```bash
python tools/download_pretrained_weights.py
python tools/prepare_detrac.py
python tools/smoke_test_dataloaders.py
```

`download_pretrained_weights.py` skips verified files. On a server receiving the prepared archive, it should report every file as verified without network access.

## Train

SimpleGrid:

```bash
python tools/train_simplegrid_l20.py --config <CONFIG> --device cuda:0
```

YOLO26 family:

```bash
python tools/train_yolo_l20.py --config <CONFIG> --device 0
```

Use `--resume <last.pt>` only for an unchanged interrupted run.

## Canonical validation

V1/V2:

```bash
python tools/evaluate_simplegrid_coco.py \
  --manifest UA-DETRAC/derived/manifests/val.jsonl \
  --checkpoint <best.pt> \
  --detector-file <detector_file from config> \
  --class-name <class_name from config> \
  --output-dir <run_dir>/validation_coco \
  --device cuda:0
```

V3/V4/V5:

```bash
python tools/evaluate_yolo_coco.py \
  --manifest UA-DETRAC/derived/manifests/val.jsonl \
  --checkpoint <best.pt> \
  --model-id <model_id from config> \
  --output-dir <run_dir>/validation_coco \
  --device 0
```

The fixed evaluator settings are score threshold `0.001`, NMS IoU `0.5`, ignored-region IoA `0.5`, COCO IoU `0.50:0.95`, and `maxDets=100`.

## Diagnose and fill the record

```bash
python tools/finalize_vision_experiment.py \
  --experiment <V1..V5> \
  --run-id <stable-run-id> \
  --training-log <metrics.jsonl-or-results.csv> \
  --metrics-json <run_dir>/validation_coco/metrics.json \
  --planned-epochs 100 \
  --update-record
```

Check `training_diagnostics.json`, `git diff -- docs/实验记录表.md`, and the referenced artifacts before committing the record.
