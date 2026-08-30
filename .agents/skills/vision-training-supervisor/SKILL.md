---
name: vision-training-supervisor
description: Monitor, validate, diagnose, and record the five ALDPM visual detection experiments. Use for launching or watching their L20 training, resuming interrupted runs, running the shared UA-DETRAC validation, checking overfitting or underfitting signals, and filling docs/实验记录表.md.
---

# Visual training supervisor

Operate only on the five experiments listed in [references/experiments.md](references/experiments.md). Read that reference before launching, resuming, validating, or recording a run.

## Preserve experiment comparability

- Use the fixed sequence split in `UA-DETRAC/derived/split.json`; regenerate it only with seed `20260828` and validation fraction `0.2`.
- Keep AdamW, early stopping, augmentation, input resolution, batch/effective batch, seed, and the canonical COCO evaluator exactly as recorded in the experiment YAML. Never silently tune one branch.
- Treat `pretrained_weights.lock.json` as immutable input provenance. Training must use files under ignored `pretrained_weights/`; do not let a training process download weights from the public internet.
- On one L20, run one formal trainer at a time. Five concurrent jobs are valid only when each has its own GPU.
- Do not use the test split for checkpoint selection, threshold tuning, early stopping, or training-curve diagnosis.

## Supervise a run

Before launch, verify the branch, clean tracked state, local weight hashes, dataset counts, selected GPU, free space, and that no competing trainer uses that GPU. Capture the exact command, branch commit, config, GPU identity, start time, and log path in the run directory.

Keep the training process observable until it exits. Check new log records and GPU health periodically without restarting a healthy run. Watch for non-finite losses, CUDA OOM, data corruption, stalled epochs, repeated worker failures, missing checkpoints, and premature process exit.

Resume from `last.pt` after an infrastructure interruption only when the config and dataset fingerprint are unchanged. Do not reduce batch size, change accumulation, learning rate, patience, augmentations, or weights without user approval because that creates a different experiment. Stop and report non-finite loss, repeatable data/model errors, or a second failure with the same cause.

Training is complete only when the process exits successfully and both the epoch log and selected checkpoint exist. Prefer `best.pt` for validation; retain `last.pt` for recovery and diagnosis.

## Validate and record

Run the family-specific canonical validation command from the reference against `UA-DETRAC/derived/manifests/val.jsonl`. Require `metrics.json`, `ground_truth.coco.json`, and `detections.coco.json`; do not copy Ultralytics' internal mAP into the shared table.

Then run `tools/finalize_vision_experiment.py` with the run ID, experiment ID, training log, canonical `metrics.json`, and `--update-record`. Inspect its generated `training_diagnostics.json` and the Markdown diff before committing.

Curve labels are trend-based signals, not proof. Confirm a suspected issue from the raw curve:

- overfitting: training loss continues down while validation loss worsens or validation AP declines;
- underfitting/not converged: at the epoch limit both training and validation are still materially improving;
- otherwise record that no clear signal was found.

Write only observed experiment records to `docs/实验记录表.md`: no estimated metrics, invented run IDs, or narrative recommendations. Record missing artifacts as missing instead of filling placeholders.
