#!/usr/bin/env python3
"""Refresh the ResNet index from the verified unified delivery, never old runs."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.tools.assemble_pruning_delivery import OUT, verify_delivery, report, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-table', action='store_true')
    args = parser.parse_args()
    all_rows = verify_delivery()
    rows = sorted((r for r in all_rows if r['model_id'] == 'resnet50_ssd'), key=lambda r:r['level'])
    baseline = rows[0]['macs']
    index = {
        'active_portfolio': str(OUT.relative_to(ROOT / 'model_library')),
        'model_id': 'resnet50_ssd', 'actual_models': 10,
        'labels': [f"P{r['level']}" for r in rows],
        'verified_at': datetime.now().astimezone().isoformat(),
        'final_manifest': str((OUT / 'manifest.json').relative_to(ROOT)),
        'final_manifest_sha256': sha(OUT / 'manifest.json'),
        'final_manifest_scope': 'all 50 models; filter model_id=resnet50_ssd',
        'report': 'docs/experiments/resnet_pruning_v2_raw_20260831/README.md',
        'source_portfolios_removed': True,
        'models': [dict(level=r['level'], label=f"P{r['level']}",
                        checkpoint=r['checkpoint']['path'], checkpoint_sha256=r['checkpoint']['sha256'],
                        validation=f"validation/resnet50_ssd__p{r['level']:02d}",
                        macs=r['macs'], macs_reduction=1-r['macs']/baseline, metrics=r['metrics']) for r in rows],
    }
    target = ROOT / 'model_library/runtime/current_resnet_models.json'
    target.write_text(json.dumps(index, ensure_ascii=False, indent=2) + '\n')
    if args.update_table:
        report(all_rows)
    print('ResNet P0–P9 index now uses only the unified delivery.')


if __name__ == '__main__':
    main()
