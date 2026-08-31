#!/usr/bin/env python3
"""Follow the new server run; verify closed COCO artifacts and final weights locally."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from model_library.runtime import sha256, VAL_CONTRACT


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--portfolio',type=Path,required=True)
    parser.add_argument('--remote',required=True)
    parser.add_argument('--ssh-command',required=True)
    args=parser.parse_args();p=args.portfolio
    records=ROOT/'docs/experiments/resnet_pruning_v2_raw_20260831';records.mkdir(parents=True,exist_ok=True)
    (p/'local_sync.pid').write_text(str(os.getpid())+'\n')
    verified={};forward_checked={}
    def rsync(source,dest,exclude=()):
        command=['rsync','-az','--timeout=120','-e',args.ssh_command]
        command.extend('--exclude='+pattern for pattern in exclude)
        subprocess.run(command+[source,str(dest)],check=True,timeout=600)
    while True:
        try:
            rsync(args.remote+'/',str(p)+'/',('*.pt','*.tmp','*.partial','local_sync*','*.local_forward.json'))
            state=json.loads((p/'run_status.json').read_text())
            rows=[]
            for proofpath in sorted((p/'validation').glob('*/verified_artifacts.json')):
                proof=json.loads(proofpath.read_text())
                assert proof['formal'] and proof['manifest_summary']==VAL_CONTRACT
                signature=json.dumps(proof['files'],sort_keys=True)
                if verified.get(str(proofpath))!=signature:
                    for name,digest in proof['files'].items():assert sha256(proofpath.parent/name)==digest
                    verified[str(proofpath)]=signature
                metrics=json.loads((proofpath.parent/'metrics.json').read_text())
                assert metrics==proof['metrics'] and len(metrics)==15
                rows.append((proofpath.parent.name,metrics))
            final_count=0
            f=p/'final_manifest.json'
            if f.exists():
                final=json.loads(f.read_text())
                for row in final['models']:
                    weight=p/row['checkpoint']
                    if not weight.exists():
                        weight.parent.mkdir(parents=True,exist_ok=True)
                        rsync(args.remote+'/'+row['checkpoint'],weight)
                    assert sha256(weight)==row['checkpoint_sha256']
                    metrics=json.loads((p/row['validation']/'metrics.json').read_text())
                    assert metrics==row['metrics']
                    assert metrics['AP50_95']>=.1 and metrics['AR_max100']>=.2
                    if row['level'] and forward_checked.get(str(weight))!=row['checkpoint_sha256']:
                        import torch
                        from model_library.pruning.yolo_v3 import fingerprint
                        from model_library.pruning.local import assert_finite
                        torch.set_num_threads(4)
                        model=torch.load(weight,map_location='cpu',weights_only=False)['model'].eval()
                        before=fingerprint(model)
                        with torch.inference_mode():assert_finite(model([torch.zeros(3,416,416)]))
                        assert fingerprint(model)==before
                        write(weight.with_suffix('.local_forward.json'),{'sha256':row['checkpoint_sha256'],
                              'finite_decoded_forward':True,'input':[1,3,416,416],'state_unchanged':True})
                        forward_checked[str(weight)]=row['checkpoint_sha256']
                        del model
                    final_count+=1
                rows=[(f"P{r['level']:02d}",r['metrics']) for r in final['models']]
            keys=['AP50','AP50_95','AP75','AP_small','AP_medium','AP_large','AR_max1','AR_max10','AR_max100','AR_small','AR_medium','AR_large','images','ground_truth_boxes','detections']
            table=['# ResNet50 + SSD 本次无微调重剪','',f"服务器状态：{state['status']}；本地最终模型：{final_count}/10。以下仅包含完整原始val结果。",'',
                   '| 模型 | '+' | '.join(keys)+' |','|---|'+'---:|'*len(keys)]
            for tag,metrics in rows:table.append('| '+tag+' | '+' | '.join(str(metrics[k]) for k in keys)+' |')
            table+=['','旧模型和根目录汇总保持不变；本次结果完成并核验后单独切换版本。','']
            (records/'README.md').write_text('\n'.join(table))
            done=state['status']=='complete' and final_count==10
            write(p/'local_sync_status.json',{'status':'complete' if done else 'following',
                  'updated_at':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'remote_status':state['status'],
                  'phase':state.get('phase'),'verified_full_val':len(rows),'final_models':final_count,
                  'local_forward_verified':len(forward_checked)})
            print(time.strftime('%H:%M:%S'),state['status'],state.get('phase'),'full_val',len(rows),'final',final_count,flush=True)
            if done or state['status'] in ('failed','partial'):return
        except Exception as exc:
            write(p/'local_sync_status.json',{'status':'retrying','time':time.strftime('%Y-%m-%dT%H:%M:%S%z'),'error':str(exc)})
            print(repr(exc),flush=True)
        time.sleep(30)


if __name__=='__main__':main()
