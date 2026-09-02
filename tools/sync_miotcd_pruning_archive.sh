#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
remote="${MIO_TCD_REMOTE:-root@connect.westd.seetacloud.com}"
port="${MIO_TCD_SSH_PORT:-28834}"
remote_root="${MIO_TCD_REMOTE_ROOT:-/root/autodl-tmp/aldpm_dataset2}"
name="miotcd_pruning_models_final_20260901"
final="$repo/model_library/$name"
staging="$repo/model_library/.$name.partial"
record_dir="$repo/model_library/runtime/records/completed_experiments/miotcd_pruning_20260901"
forward_report="$record_dir/archive_verification_remote_forward.json"
forward_staging="$record_dir/.archive_verification_remote_forward.json.partial"
staging_check="$(mktemp /tmp/miotcd_staging_verification.XXXXXX)"
ssh_command="ssh -p $port -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null"

cleanup() {
  rm -f "$staging_check"
}
trap cleanup EXIT

if [[ -e "$final" ]]; then
  echo "final archive already exists; refusing to replace: $final" >&2
  exit 1
fi
mkdir -p "$staging" "$record_dir"

rsync -a --partial --progress -e "$ssh_command" \
  "$remote:$remote_root/code/model_library/$name/" \
  "$staging/"
rsync -a --partial --progress -e "$ssh_command" \
  "$remote:$remote_root/runs/supervision/miotcd_pruning_archive_verification.json" \
  "$forward_staging"

export PYTHONPYCACHEPREFIX=/tmp/miotcd_sync_pycache
python3 "$repo/model_library/sourcecode/tools/verify_miotcd_pruning_archive.py" \
  --archive "$staging" \
  --device cpu \
  --skip-forward \
  --output "$staging_check"

mv "$staging" "$final"
mv "$forward_staging" "$forward_report"
"$repo/tools/finalize_local_miotcd_pruning.sh" "$final" "$forward_report"
echo "MIO-TCD pruning archive synchronized, verified, and recorded: $final"
