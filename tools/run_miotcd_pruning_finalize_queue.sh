#!/usr/bin/env bash
set -euo pipefail

root="/root/autodl-tmp/aldpm_dataset2"
repo="$root/code"
supervision="$root/runs/supervision"
gpu0="$supervision/miotcd_pruning_gpu0.state.log"
gpu1="$supervision/miotcd_pruning_gpu1.state.log"
state="$supervision/miotcd_pruning_finalize.state.log"
python_bin="/root/miniconda3/bin/python"

stamp() {
  printf '%s %s\n' "$(date --iso-8601=seconds)" "$*" | tee -a "$state"
}

stamp "waiting_for_both_pruning_queues"
while true; do
  if grep -q "pruning_failed\|missing_completed_training_artifacts\|incomplete_validation_requires_inspection\|insufficient_disk" "$gpu0" "$gpu1" 2>/dev/null; then
    stamp "upstream_queue_failed"
    exit 1
  fi
  if grep -q "queue_complete gpu=0" "$gpu0" 2>/dev/null && grep -q "queue_complete gpu=1" "$gpu1" 2>/dev/null; then
    break
  fi
  sleep 30
done

cd "$repo"
export PATH="/root/miniconda3/bin:$PATH"
export PYTHONPYCACHEPREFIX=/tmp/miotcd_pruning_finalize_pycache
stamp "assemble_start"
"$python_bin" model_library/sourcecode/tools/assemble_miotcd_pruning.py \
  > "$supervision/miotcd_pruning_assemble.log" 2>&1
stamp "assemble_complete output=model_library/miotcd_pruning_models_final_20260901"
stamp "archive_verification_start models=50"
"$python_bin" model_library/sourcecode/tools/verify_miotcd_pruning_archive.py \
  --device cuda:0 \
  --output "$supervision/miotcd_pruning_archive_verification.json" \
  > "$supervision/miotcd_pruning_archive_verification.log" 2>&1
stamp "archive_verification_complete models=50"
