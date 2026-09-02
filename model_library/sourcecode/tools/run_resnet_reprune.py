#!/usr/bin/env python3
"""Server-only raw ResNet search and canonical full-val queue, in a new portfolio."""
import argparse
import concurrent.futures
import gc
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
os.environ['ALDPM_STRICT_FP32'] = '1'
from model_library.runtime import VAL_CONTRACT, sha256
from model_library.data_contract import manifest_summary


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def now():
    return time.strftime('%Y-%m-%dT%H:%M:%S%z')


def load(path, digest, device):
    import torch
    from model_library.vision_eval.ssd import load_checkpoint
    assert sha256(path) == digest
    obj = torch.load(path, map_location='cpu', weights_only=False)
    if obj.get('format') == 'aldpm_physical_module_v1':
        assert obj['model_id'] == 'resnet50_ssd'
        return obj['model'].float().to(device).eval()
    del obj
    return load_checkpoint(path, device)[0]


def evaluate_worker(args):
    import torch
    from model_library.vision_eval.ssd import evaluate
    from model_library.pruning.yolo_v3 import FIELDS, fingerprint
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.formal:
        assert manifest_summary(args.manifest) == VAL_CONTRACT
    else:
        assert args.manifest == args.portfolio / 'manifests/probe.jsonl'
        assert len(args.manifest.read_text().splitlines()) == 1024
    assert not args.output.exists(), 'Never overwrite an incomplete evaluation'
    model = load(args.checkpoint, args.sha256, 'cuda:0')
    before = fingerprint(model)
    torch.cuda.reset_peak_memory_stats()
    metrics = evaluate(model, args.manifest, args.output, device='cuda:0',
                       batch_size=args.batch, workers=4)
    assert fingerprint(model) == before
    assert set(metrics) == set(FIELDS)
    assert all(math.isfinite(v) for v in metrics.values())
    if args.formal:
        assert metrics['images'] == 16473 and metrics['ground_truth_boxes'] == 121644
    perfpath = args.output / 'performance.json'
    perf = json.loads(perfpath.read_text())
    perf.update(peak_gpu_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                peak_gpu_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
    write(perfpath, perf)
    write(args.output / 'verified_artifacts.json', {
        'formal': args.formal, 'metrics': metrics, 'checkpoint_sha256': args.sha256,
        'manifest_summary': manifest_summary(args.manifest), 'manifest_sha256': sha256(args.manifest),
        'state_unchanged': True, 'batch_size': args.batch, 'command': sys.argv,
        'finished_at': now(), 'files': {n: sha256(args.output/n) for n in
            ['metrics.json', 'ground_truth.coco.json', 'detections.coco.json', 'performance.json']}})


def evaluate(portfolio, row, tag, batch=16, formal=False):
    output = portfolio / ('validation' if formal else 'probes') / tag
    marker = output / 'verified_artifacts.json'
    if marker.exists():
        proof = json.loads(marker.read_text())
        assert proof['checkpoint_sha256'] == row['checkpoint_sha256'] and proof['formal'] == formal
        for name, digest in proof['files'].items():
            assert sha256(output/name) == digest
        return proof['metrics']
    manifest = ROOT/'datasets/UA-DETRAC/derived/manifests/val.jsonl' if formal else portfolio/'manifests/probe.jsonl'
    command = [sys.executable, '-u', __file__, '--portfolio', str(portfolio), '--evaluate',
               '--checkpoint', str(portfolio/row['checkpoint']), '--sha256', row['checkpoint_sha256'],
               '--manifest', str(manifest), '--output', str(output), '--batch', str(batch)]
    if formal:
        command.append('--formal')
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output.with_suffix('.command.json'), {'command': command, 'started_at': now()})
    with output.with_suffix('.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads(marker.read_text())['metrics']


def main(args):
    import torch
    from model_library.pruning.local import RawDetector, convolutions, profile, macs, taylor_scores, save_candidate, assert_finite
    from model_library.pruning.resnet_raw import proposal, replay, fingerprint, probe_accept, quality
    from model_library.pruning.yolo_v3_search import choose_spread
    p = args.portfolio
    config = json.loads((p/'manifests/config.json').read_text())
    assert config['gradient_updates'] == 0 and not config['bn_recalibration']
    assert (p/'manifests/data_verified.json').exists(), 'Image-byte and annotation verification required before launch'
    assert manifest_summary(ROOT/'datasets/UA-DETRAC/derived/manifests/val.jsonl') == VAL_CONTRACT
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    status_path = p/'run_status.json'
    if status_path.exists():
        prior = json.loads(status_path.read_text())
        if prior['status'] == 'complete':
            return
        raise RuntimeError('Existing interrupted run requires inspection; refusing duplicate or blind resume')
    state = {'status': 'running', 'pid': os.getpid(), 'started_at': now(), 'phase': 'baseline',
             'gradient_updates': 0, 'bn_recalibration': False, 'accepted': [], 'rejected': []}
    write(status_path, state)
    original = json.loads((p/'original.json').read_text())
    model = load(p/original['checkpoint'], original['checkpoint_sha256'], 'cuda:0')
    view = RawDetector(model, 'resnet50_ssd').eval()
    example = torch.rand(1, 3, 416, 416, device='cuda:0')
    spatial, excluded = profile(view, example)
    base = macs(view, spatial, excluded)
    original.update(macs=base, parameters=sum(x.numel() for x in view.parameters()))
    widths = {n: m.out_channels for n, m in convolutions(view).items()}
    head_state = fingerprint(view.network.detector.head)
    original['metrics'] = evaluate(p, original, 'p00', formal=True)
    baseline = evaluate(p, original, 'baseline_probe')
    records = list(map(json.loads, (p/'manifests/score.jsonl').read_text().splitlines()))
    assert len(records) == 256
    previous, history, banned = baseline, [], set()
    cap, step, rejection_streak = .2, .005, 0
    state.update(base_macs=base, baseline_probe=baseline, original=original)
    for attempt in range(1, config['max_attempts']+1):
        current = macs(view, spatial, excluded)
        if 1-current/base >= config['max_macs_reduction']-.0001:
            state['search_stop_reason'] = 'mac_limit_reached'
            break
        state.update(phase='taylor_scoring', attempt=attempt, macs_reduction=1-current/base, updated_at=now())
        write(status_path, state)
        before = fingerprint(view.network)
        score_modules, losses = taylor_scores(view, records, 'cuda:0', 416)
        assert fingerprint(view.network) == before, 'Scoring must not update parameters or BN'
        names = {m: n for n, m in view.named_modules()}
        scores = {names[m]: value for m, value in score_modules.items()}
        del score_modules
        budget = min(int(base*step), max(0, int(current-base*(1-config['max_macs_reduction']))))
        while True:
            trial, ops, actual = proposal(view, example, scores, widths, cap, budget, banned)
            if ops or cap >= .5:
                break
            del trial
            cap = round(cap+.1, 1)
        if not ops:
            state['search_stop_reason'] = 'safe_internal_capacity_exhausted'
            break
        assert fingerprint(trial.network.detector.head) == head_state
        assert 0 < current-actual <= budget
        with torch.inference_mode():
            assert_finite(trial.network([example[0]]))
        path = p/'trials'/f't{attempt:03d}.pt'
        path.parent.mkdir(exist_ok=True)
        saved = save_candidate(trial, path, {'original_sha256': original['checkpoint_sha256'],
            'gradient_updates': 0, 'bn_recalibration': False, 'operations': history+ops}, example)
        row = {'attempt': attempt, 'checkpoint': str(path.relative_to(p)),
               'checkpoint_sha256': saved['checkpoint_sha256'], 'macs': actual,
               'parameters': sum(x.numel() for x in trial.parameters()), 'macs_reduction': 1-actual/base,
               'operations': history+ops, 'state_fingerprint': fingerprint(trial.network), 'layer_cap': cap}
        state.update(phase='probe', updated_at=now());write(status_path, state)
        metrics = evaluate(p, row, f't{attempt:03d}')
        passed, reason = probe_accept(previous, metrics, baseline)
        row.update(probe=metrics, accepted=passed, decision=reason)
        write(path.with_suffix('.json'), row)
        if passed:
            state['accepted'].append(row)
            history += ops
            del view
            view, previous, step, rejection_streak = trial, metrics, .005, 0
        else:
            state['rejected'].append(row)
            del trial
            step = max(.00125, step/2)
            rejection_streak += 1
            if rejection_streak >= 3:
                banned.update(op['root'] for op in ops)
                rejection_streak, step = 0, .005
        write(status_path, state)
        print(json.dumps({'attempt': attempt, 'accepted': passed, 'macs_reduction': 1-actual/base,
                          'probe_AP': metrics['AP50_95'], 'reason': reason}), flush=True)
        if len(state['rejected']) >= 12:
            state['search_stop_reason'] = 'rejection_budget_reached'
            break
        gc.collect();torch.cuda.empty_cache()
    state.setdefault('search_stop_reason', 'attempt_budget_reached')
    del view, model
    gc.collect();torch.cuda.empty_cache()
    if len(state['accepted']) < 9:
        state.update(status='partial', phase='insufficient_nonzero_candidates', finished_at=now())
        write(status_path, state);return
    # Measure real memory on the original model; retain canonical FP32 metrics.
    state.update(phase='batch_calibration', updated_at=now());write(status_path, state)
    calibration = []
    reference = baseline
    for batch in (16, 32, 64):
        tag = 'baseline_probe' if batch == 16 else f'batch{batch}'
        try:
            measured = evaluate(p, original, tag, batch=batch)
        except subprocess.CalledProcessError:
            log = (p/'probes'/tag).with_suffix('.log').read_text()
            if 'out of memory' in log.lower():
                calibration.append({'batch': batch, 'oom': True});break
            raise
        assert all(abs(measured[k]-reference[k]) <= 1e-4 for k in reference if k.startswith(('AP','AR')))
        assert measured['images'] == reference['images'] and measured['ground_truth_boxes'] == reference['ground_truth_boxes']
        assert abs(measured['detections']-reference['detections']) <= max(2,reference['detections']*.005)
        perf = json.loads((p/'probes'/tag/'performance.json').read_text())
        memory = perf['peak_gpu_reserved_mib']*1.2+512
        jobs = min(4, int((torch.cuda.get_device_properties(0).total_memory/2**20*.85-1024)//memory))
        if jobs >= 1:
            calibration.append({'batch': batch, 'jobs': jobs, 'estimated_memory_mib': memory*jobs+1024,
                                'estimated_ips': perf['images_per_second']*jobs, 'performance': perf})
    options = [r for r in calibration if 'jobs' in r]
    best = max(r['estimated_ips'] for r in options)
    execution = max((r for r in options if r['estimated_ips'] >= best*.9), key=lambda r:r['estimated_memory_mib'])
    write(p/'execution_policy.json', {'selected': execution, 'calibration': calibration,
          'estimated_throughput_is_not_measured_concurrent_throughput': True})
    selected = choose_spread(state['accepted'], 9, base, baseline['AP50_95'])
    write(p/'selection_plan.json', {'selected': selected, 'quality_AP_min': .1, 'quality_AR100_min': .2})
    # Independent replay proves every selected tensor derives from the original weights.
    for row in selected:
        state.update(phase='verify_original_replay', candidate=row['attempt'], updated_at=now());write(status_path, state)
        fresh = RawDetector(load(p/original['checkpoint'], original['checkpoint_sha256'], 'cuda:0'), 'resnet50_ssd')
        replay(fresh, row['operations'], example, widths)
        assert fingerprint(fresh.network) == row['state_fingerprint']
        assert fingerprint(fresh.network.detector.head) == head_state
        del fresh;gc.collect();torch.cuda.empty_cache()
    checked = {}
    def full(row):
        metrics = evaluate(p, row, f"t{row['attempt']:03d}", batch=execution['batch'], formal=True)
        return dict(row, metrics=metrics, quality_passed=quality(metrics),
                    validation=f"validation/t{row['attempt']:03d}")
    state.update(phase='deepest_full_val', updated_at=now());write(status_path, state)
    deep = full(selected[-1]);checked[deep['attempt']] = deep
    state.update(phase='parallel_full_val', jobs=execution['jobs'], batch=execution['batch'],
                 completed_full_val=[deep['attempt']], updated_at=now());write(status_path, state)
    with concurrent.futures.ThreadPoolExecutor(max_workers=execution['jobs']) as pool:
        futures = [pool.submit(full, row) for row in selected[:-1]]
        for future in concurrent.futures.as_completed(futures):
            row = future.result();checked[row['attempt']] = row
            state.update(completed_full_val=sorted(checked), updated_at=now());write(status_path, state)
    write(p/'initial_nine_full_val.json', list(checked.values()))
    # Fill failed slots using lighter already-accepted candidates, never zero-AP placeholders.
    for row in sorted(state['accepted'], key=lambda r:r['macs']):
        good = [r for r in checked.values() if r['quality_passed']]
        if len(good) >= 9 or len(checked) >= 15:
            break
        if row['attempt'] not in checked:
            failed = [r for r in checked.values() if not r['quality_passed']]
            if failed and row['macs'] > max(r['macs'] for r in failed):
                checked[row['attempt']] = full(row)
    good = [r for r in checked.values() if r['quality_passed']]
    final = [dict(original, level=0, validation='validation/p00')]
    if len(good) >= 9:
        for level, row in enumerate(choose_spread(good, 9, base, baseline['AP50_95']), 1):
            dest = p/'models'/f'resnet50_ssd__p{level:02d}__raw.pt'
            shutil.copy2(p/row['checkpoint'], dest)
            assert sha256(dest) == row['checkpoint_sha256']
            final.append(dict(row, level=level, checkpoint=str(dest.relative_to(p))))
    status = 'complete' if len(final) == 10 else 'partial'
    write(p/'final_manifest.json', {'status': status, 'models': final, 'actual_models': len(final),
          'finished_at': now(), 'full_val_checks': len(checked)+1, 'all_checks': list(checked.values())})
    state.update(status=status, phase='finished', final_models=len(final), finished_at=now())
    write(status_path, state)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--portfolio', type=Path, required=True)
    ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--sha256')
    ap.add_argument('--manifest', type=Path)
    ap.add_argument('--output', type=Path)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--formal', action='store_true')
    args = ap.parse_args()
    if args.evaluate:
        evaluate_worker(args)
    else:
        try:
            main(args)
        except Exception:
            write(args.portfolio/'failure.json', {'time': now(), 'traceback': traceback.format_exc()})
            status_path = args.portfolio/'run_status.json'
            if status_path.exists():
                state = json.loads(status_path.read_text())
                if state.get('pid') == os.getpid():
                    state.update(status='failed', updated_at=now())
                    write(status_path, state)
            raise
