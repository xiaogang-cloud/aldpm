#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <physical-gpu> <wait-model-id> <prune-model-id>..." >&2
  exit 2
fi

physical_gpu="$1"
wait_model="$2"
shift 2
models=("$@")

repo="/root/autodl-tmp/aldpm_dataset2/code"
python_bin="/root/miniconda3/bin/python"
supervision="/root/autodl-tmp/aldpm_dataset2/runs/supervision"
manifest="/root/autodl-tmp/aldpm_dataset2/data/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/val.jsonl"
train_manifest="/root/autodl-tmp/aldpm_dataset2/data/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/train.jsonl"
state="$supervision/miotcd_pruning_gpu${physical_gpu}.state.log"
ready_marker="$supervision/${wait_model}.ready_for_pruning.json"

mkdir -p "$supervision"
cd "$repo"
export PATH="/root/miniconda3/bin:$PATH"
export CUDA_VISIBLE_DEVICES="$physical_gpu"
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX="/tmp/miotcd_pruning_pycache_gpu${physical_gpu}"

stamp() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$state"
}

trainer_running() {
  pgrep -f "train_yolo_l20.py.*v[0-9]_yolo26_.*${wait_model#yolo26_}.*yaml" >/dev/null
}

stamp "waiting_for_explicit_training_completion model=$wait_model gpu=$physical_gpu marker=$ready_marker"
while [[ ! -s "$ready_marker" ]]; do
  sleep 30
done
stamp "completion_marker_observed model=$wait_model marker_sha256=$(sha256sum "$ready_marker" | cut -d' ' -f1)"

# The marker is necessary but not sufficient: require the actual trainer to be
# absent twice so a stale or premature marker cannot overlap post-processing.
while trainer_running; do
  stamp "marker_present_but_trainer_still_running model=$wait_model"
  sleep 30
done
sleep 10
if trainer_running; then
  stamp "training_reappeared model=$wait_model"
  exit 1
fi

# A separate training supervisor may already have started the canonical pass.
# Reuse its complete evidence instead of launching a duplicate evaluator.
while pgrep -f "evaluate_yolo_coco.py.*${wait_model}" >/dev/null; do
  stamp "waiting_for_existing_validation model=$wait_model"
  sleep 30
done

best="model_library/logs/miotcd_binary/$wait_model/weights/best.pt"
results="model_library/logs/miotcd_binary/$wait_model/results.csv"
if [[ ! -s "$best" || ! -s "$results" || $(wc -l < "$results") -lt 2 ]]; then
  stamp "missing_completed_training_artifacts model=$wait_model"
  exit 1
fi

validation=""
for candidate in model_library/logs/miotcd_binary/"$wait_model"/validation_coco_best*; do
  if [[ -s "$candidate/metrics.json" && -s "$candidate/ground_truth.coco.json" && -s "$candidate/detections.coco.json" ]]; then
    validation="$candidate"
  fi
done
if [[ -z "$validation" ]]; then
  validation="model_library/logs/miotcd_binary/$wait_model/validation_coco_best"
fi
if [[ ! -s "$validation/metrics.json" ]]; then
  if [[ -e "$validation" ]]; then
    stamp "incomplete_validation_requires_inspection model=$wait_model path=$validation"
    exit 1
  fi
  stamp "canonical_validation_start model=$wait_model"
  "$python_bin" model_library/sourcecode/tools/evaluate_yolo_coco.py \
    --manifest "$manifest" \
    --checkpoint "$best" \
    --model-id "$wait_model" \
    --output-dir "$validation" \
    --device 0 \
    --image-size 640 \
    --batch-size 32 \
    --workers 4 \
    > "$supervision/${wait_model}.canonical_validation.log" 2>&1
  stamp "canonical_validation_complete model=$wait_model"
fi

stamp "prepare_start model=$wait_model"
"$python_bin" model_library/sourcecode/tools/run_miotcd_pruning.py prepare --model-id "$wait_model" \
  --train-manifest "$train_manifest" \
  --val-manifest "$manifest" \
  --baseline-validation "$validation" \
  >> "$supervision/${wait_model}.pruning_prepare.log" 2>&1
stamp "prepare_complete model=$wait_model"

for model in "${models[@]}"; do
  data_free=$(df --output=avail -B1 /root/autodl-tmp | tail -n 1 | tr -d ' ')
  scratch_free=$(df --output=avail -B1 / | tail -n 1 | tr -d ' ')
  if (( data_free < 6442450944 || scratch_free < 6442450944 )); then
    stamp "insufficient_disk model=$model data_free=$data_free scratch_free=$scratch_free"
    exit 1
  fi
  stamp "disk_preflight model=$model data_free=$data_free scratch_free=$scratch_free"
  stamp "pruning_start model=$model gpu=$physical_gpu"
  if "$python_bin" model_library/sourcecode/tools/run_miotcd_pruning.py prune --model-id "$model" \
      --scratch-root /root/miotcd_pruning_scratch \
      --val-manifest "$manifest" \
      --formal-jobs 4 \
      > "$supervision/${model}.pruning.log" 2>&1; then
    stamp "pruning_complete model=$model gpu=$physical_gpu"
  else
    first_code=$?
    stamp "pruning_retry_start model=$model gpu=$physical_gpu first_exit=$first_code"
    if "$python_bin" model_library/sourcecode/tools/run_miotcd_pruning.py prune --model-id "$model" \
        --scratch-root /root/miotcd_pruning_scratch \
        --val-manifest "$manifest" \
        --formal-jobs 4 \
        --resume \
        >> "$supervision/${model}.pruning.log" 2>&1; then
      stamp "pruning_complete_after_resume model=$model gpu=$physical_gpu"
    else
      code=$?
      stamp "pruning_failed model=$model gpu=$physical_gpu first_exit=$first_code resume_exit=$code"
      exit "$code"
    fi
  fi
done

stamp "queue_complete gpu=$physical_gpu models=${models[*]}"
