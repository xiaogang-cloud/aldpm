#!/usr/bin/env bash
set -euo pipefail

repo="/root/autodl-tmp/aldpm_dataset2/code"
python_bin="/root/miniconda3/bin/python"
supervision="/root/autodl-tmp/aldpm_dataset2/runs/supervision"
portfolio="$repo/model_library/runtime/experiments/miotcd_pruning_20260901"
val_manifest="/root/autodl-tmp/aldpm_dataset2/data/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/val.jsonl"
state="$supervision/miotcd_pruning_gpu0.state.log"

mkdir -p "$supervision"
cd "$repo"
export PATH="/root/miniconda3/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/miotcd_pruning_pycache_gpu0_overlap

stamp() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$state"
}

family_complete() {
  local model="$1"
  "$python_bin" - "$portfolio/families/$model/final_manifest.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(1)
record = json.loads(path.read_text())
raise SystemExit(0 if record.get("status") == "complete" and len(record.get("models", [])) == 10 else 1)
PY
}

prune_family() {
  local model="$1"
  local log="$supervision/${model}.pruning.log"
  if family_complete "$model"; then
    stamp "pruning_already_complete model=$model gpu=0"
    return
  fi
  stamp "overlap_pruning_start model=$model gpu=0 probe_batch=8 formal_batch=8"
  if "$python_bin" model_library/sourcecode/tools/run_miotcd_pruning.py prune \
      --model-id "$model" \
      --scratch-root /root/miotcd_pruning_scratch \
      --val-manifest "$val_manifest" \
      --probe-batch 8 \
      --formal-batch 8 \
      --formal-jobs 4 \
      --workers 2 \
      > "$log" 2>&1; then
    stamp "overlap_pruning_complete model=$model gpu=0"
    return
  else
    local first_code=$?
    stamp "overlap_pruning_resume model=$model gpu=0 first_exit=$first_code"
    "$python_bin" model_library/sourcecode/tools/run_miotcd_pruning.py prune \
      --model-id "$model" \
      --scratch-root /root/miotcd_pruning_scratch \
      --val-manifest "$val_manifest" \
      --probe-batch 8 \
      --formal-batch 8 \
      --formal-jobs 4 \
      --workers 2 \
      --resume \
      >> "$log" 2>&1
    stamp "overlap_pruning_complete_after_resume model=$model gpu=0"
  fi
}

stamp "overlap_queue_start training_preserved=true models=yolo26_native,resnet50_ssd,vgg19_ssd"
prune_family yolo26_native
prune_family resnet50_ssd
prune_family vgg19_ssd
stamp "completed_existing_three; waiting_for_yolo26_effv2s"

# Continue with the original completion-gated path for the still-training V5.
exec "$repo/tools/run_miotcd_pruning_queue.sh" 0 yolo26_effv2s yolo26_effv2s
