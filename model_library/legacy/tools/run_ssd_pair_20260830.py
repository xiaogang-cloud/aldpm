#!/usr/bin/env python3
"""Run the user-authorized b256 AMP SSD smoke gate, then two fresh 16-epoch runs."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'runs/ssd_pair_b256_ampfix_20260830'
MODELS = ('vgg19_ssd', 'resnet50_ssd')


def record(state):
    state['updated_at'] = time.strftime('%Y-%m-%dT%H:%M:%S%z')
    temporary = CONTROL / 'state.tmp'
    temporary.write_text(json.dumps(state, indent=2))
    temporary.replace(CONTROL / 'state.json')
    print(json.dumps(state), flush=True)


def run_stage(stage):
    jobs = []
    state = {'stage': stage, 'status': 'running', 'jobs': []}
    for gpu, model in enumerate(MODELS):
        config = f'vision_experiments/{model}_pro6000_b256_ampfix_{stage}_20260830.yaml'
        log_path = CONTROL / f'{model}.{stage}.log'
        handle = log_path.open('x')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', HF_HUB_OFFLINE='1',
                   CUBLAS_WORKSPACE_CONFIG=':4096:8')
        command = [sys.executable, 'tools/train_ssd.py', '--config', config, '--device', 'cuda:0']
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        jobs.append((process, handle, model))
        state['jobs'].append(dict(model=model, gpu=gpu, pid=process.pid, command=command,
                                  config_sha256=hashlib.sha256((ROOT/config).read_bytes()).hexdigest(),
                                  log=str(log_path)))
    record(state)
    while any(process.poll() is None for process, _, _ in jobs):
        time.sleep(5)
    for process, handle, model in jobs:
        handle.close()
        (CONTROL / f'{model}.{stage}.exit').write_text(str(process.returncode)+'\n')
    state['returncodes'] = {model: process.returncode for process, _, model in jobs}
    state['status'] = 'processes_exited'
    record(state)
    if any(process.returncode != 0 for process, _, _ in jobs):
        raise RuntimeError(f'{stage} failed: {state["returncodes"]}; no automatic retry or batch change')
    # Gate on complete epoch histories AND finite saved tensors, not process exit alone.
    import torch
    expected = 1 if stage == 'smoke' else 16
    prefix = 'smoke' if stage == 'smoke' else 'vision'
    for model in MODELS:
        output = ROOT / f'runs/{prefix}_ssd_pro6000_b256_ampfix_20260830/{model}'
        rows = [json.loads(line) for line in (output/'metrics.jsonl').read_text().splitlines()]
        if len(rows) != expected or [row['epoch'] for row in rows] != list(range(1, expected+1)):
            raise RuntimeError(f'{model}: incomplete {stage} history')
        for row in rows:
            if not all(math.isfinite(value) for value in row.values() if isinstance(value, (int,float))):
                raise RuntimeError(f'{model}: non-finite {stage} metric')
            success, skipped = row['successful_updates'], row['overflow_updates']
            if success <= 0 or row['nonzero_gradient_updates'] <= 0:
                raise RuntimeError(f'{model}: no successful learning updates')
            if skipped / (success + skipped) > .25:
                raise RuntimeError(f'{model}: excessive skipped AMP updates')
            if row['backbone_probe_l2_delta'] <= 0 or row['head_probe_l2_delta'] <= 0:
                raise RuntimeError(f'{model}: backbone/head weight probe did not change')
            if stage == 'smoke' and not row['probe_loss_after'] < row['probe_loss_before']:
                raise RuntimeError(f'{model}: fixed training-probe loss did not improve; needs review')
        for name in ['best.pt','last.pt'] + [f'epoch_{i:03d}.pt' for i in range(1, expected+1)]:
            checkpoint = torch.load(output/name, map_location='cpu', weights_only=True)
            if checkpoint['model_id'] != model or checkpoint['architecture_revision'] != 'classic_ssd3_v1':
                raise RuntimeError(f'{model}: wrong checkpoint identity')
            if any(not torch.isfinite(v).all() for v in checkpoint['model_state_dict'].values()
                   if v.is_floating_point()):
                raise RuntimeError(f'{model}: non-finite saved parameter')
            del checkpoint
    state['status'] = 'passed'
    record(state)


def main():
    CONTROL.mkdir(parents=True, exist_ok=False)
    try:
        run_stage('smoke')
        # Fresh pretrained initialization: deliberately no --resume and separate output paths.
        run_stage('e16')
        record({'stage':'complete', 'status':'complete', 'canonical_validation':'not_started'})
    except Exception as error:
        record({'stage':'failed', 'status':'failed', 'error':str(error)})
        raise


if __name__ == '__main__':
    main()
