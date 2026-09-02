#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
archive="${1:-$repo/model_library/miotcd_pruning_models_final_20260901}"
remote_forward="${2:-$repo/model_library/runtime/records/completed_experiments/miotcd_pruning_20260901/archive_verification_remote_forward.json}"
record_dir="$repo/model_library/runtime/records/completed_experiments/miotcd_pruning_20260901"
local_verification="$record_dir/archive_verification_local_hashes.json"
document="$repo/docs/实验数据-MIO-TCD.md"

if [[ ! -s "$archive/manifest.json" ]]; then
  echo "missing downloaded archive manifest: $archive/manifest.json" >&2
  exit 1
fi
if [[ ! -s "$remote_forward" ]]; then
  echo "missing remote full-forward verification report: $remote_forward" >&2
  exit 1
fi

mkdir -p "$record_dir"
export PYTHONPYCACHEPREFIX=/tmp/miotcd_local_finalize_pycache
python3 "$repo/model_library/sourcecode/tools/verify_miotcd_pruning_archive.py" \
  --archive "$archive" \
  --device cpu \
  --skip-forward \
  --output "$local_verification"
python3 "$repo/model_library/sourcecode/tools/update_miotcd_pruning_record.py" \
  --archive "$archive" \
  --verification "$local_verification" \
  --forward-verification "$remote_forward" \
  --document "$document"

echo "local MIO-TCD pruning archive hashes verified and experiment record updated"
