#!/usr/bin/env bash
set -uo pipefail

repo="/root/autodl-tmp/aldpm_dataset2/code"
python_bin="/root/miniconda3/bin/python"
portfolio="$repo/model_library/runtime/experiments/miotcd_pruning_20260901"
scratch="/root/miotcd_pruning_scratch"
manifest="/root/autodl-tmp/aldpm_dataset2/data/MIO-TCD/derived/car_vs_other_motor_vehicle/manifests/val.jsonl"
supervision="/root/autodl-tmp/aldpm_dataset2/runs/supervision"
parent_pid="${1:?usage: $0 <native-pruner-pid>}"

cd "$repo"
export PATH="/root/miniconda3/bin:$PATH"
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1
export PYTHONPYCACHEPREFIX=/tmp/miotcd_parallel_formal_pycache

parent_cmd="$(ps -p "$parent_pid" -o cmd= 2>/dev/null || true)"
if [[ "$parent_cmd" != *"run_miotcd_pruning.py prune --model-id yolo26_native"* ]]; then
  echo "refusing to pause unexpected parent pid=$parent_pid cmd=$parent_cmd" >&2
  exit 1
fi

resumed=0
resume_parent() {
  if (( resumed == 0 )); then
    kill -CONT "$parent_pid" 2>/dev/null || true
    resumed=1
  fi
}
trap resume_parent EXIT INT TERM

kill -STOP "$parent_pid"
printf '%s parallel_formal_start parent_pid=%s candidates=13,16,17,18\n' \
  "$(date --iso-8601=seconds)" "$parent_pid" \
  | tee -a "$supervision/miotcd_pruning_gpu0.state.log"

pids=()
for candidate in 13 16 17 18; do
  log="$supervision/yolo26_native.c$(printf '%02d' "$candidate").parallel_formal.log"
  "$python_bin" model_library/sourcecode/tools/run_miotcd_parallel_formal.py \
    --model-id yolo26_native \
    --candidate "$candidate" \
    --portfolio "$portfolio" \
    --scratch-root "$scratch" \
    --val-manifest "$manifest" \
    --batch-size 8 \
    --workers 2 \
    > "$log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  wait "$pid" || failed=1
done
resume_parent
trap - EXIT INT TERM

printf '%s parallel_formal_complete parent_pid=%s failed=%s\n' \
  "$(date --iso-8601=seconds)" "$parent_pid" "$failed" \
  | tee -a "$supervision/miotcd_pruning_gpu0.state.log"
exit "$failed"
