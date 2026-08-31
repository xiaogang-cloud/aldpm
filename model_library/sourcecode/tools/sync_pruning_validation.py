#!/usr/bin/env python3
"""Copy each completed GPU result locally, verify hashes, and refresh records."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from model_library.tools.prepare_pruning_portfolio import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--portfolio', type=Path, required=True)
    parser.add_argument('--records', type=Path, required=True)
    parser.add_argument('--remote', required=True, help='user@host:/absolute/run/path')
    parser.add_argument('--ssh-command', required=True)
    parser.add_argument('--follow', action='store_true')
    parser.add_argument('--interval', type=int, default=30)
    args = parser.parse_args()
    destination = args.portfolio/'validation_5090_r1'
    destination.mkdir(exist_ok=True)
    state_path = args.portfolio/'local_sync_status.json'
    inventory = json.loads((args.portfolio/'candidate_inventory.json').read_text())
    expected = {(r['model_id'],r['level']):r['checkpoint_sha256'] for r in inventory['models']}
    verified = {}
    last_report_signature = None

    def rsync(source, target):
        subprocess.run(['rsync','-az','--partial','--timeout=120','-e',args.ssh_command,
                        source,str(target)],check=True,timeout=600)

    while True:
        try:
            snapshot = args.portfolio/'remote_status_snapshot.json'
            rsync(args.remote+'/validation_5090_r1/status.json',snapshot)
            status = json.loads(snapshot.read_text())
            report_signature = sha256(snapshot)
            if status['inventory_sha256'] != sha256(args.portfolio/'candidate_inventory.json'):
                raise ValueError('remote inventory differs from local inventory')
            completed = [r for r in status['results'] if r['status']=='complete']
            changed = False
            for row in completed:
                key = (row['model_id'],row['level'])
                if row['checkpoint_sha256'] != expected[key]:
                    raise ValueError('checkpoint identity mismatch')
                name = '{}__p{:02d}'.format(*key)
                signature = json.dumps(row['evidence'],sort_keys=True)
                if verified.get(name)==signature:
                    continue
                rsync(args.remote+'/validation_5090_r1/'+name,destination)
                rsync(args.remote+'/validation_5090_r1/'+name+'.log',destination)
                for file,digest in row['evidence'].items():
                    if sha256(destination/name/file)!=digest:
                        raise ValueError('downloaded evidence hash mismatch: '+name+'/'+file)
                verified[name]=signature; changed=True
                print('Verified locally: '+name,flush=True)
            # Publish a snapshot only after all its completed artifacts exist locally.
            (destination/'status.json').write_text(json.dumps(status,indent=2)+'\n')
            if changed or report_signature != last_report_signature or not (args.records/'README.md').exists():
                subprocess.run([sys.executable,str(ROOT/'model_library/sourcecode/tools/report_pruning_validation.py'),
                                '--portfolio',str(args.portfolio),'--evidence-root',str(destination),
                                '--output-dir',str(args.records)],check=True)
                readme=args.records/'README.md'
                if (args.records/'RUN.md').exists():
                    readme.write_text(readme.read_text()+'\n[服务器运行位置与配置变更记录](RUN.md)\n')
                last_report_signature = report_signature
            done=status['status']=='complete' and len(completed)==50
            state_path.write_text(json.dumps(dict(status='complete' if done else 'following',
                updated_at=datetime.now().astimezone().isoformat(),locally_verified=len(verified),
                remote_completed=len(completed),remote_status=status['status'],
                destination=str(destination),records=str(args.records)),indent=2)+'\n')
            if done or not args.follow:
                return
        except Exception as exc:
            state_path.write_text(json.dumps(dict(status='retrying' if args.follow else 'failed',
                updated_at=datetime.now().astimezone().isoformat(),error=str(exc),
                locally_verified=len(verified)),indent=2)+'\n')
            print(str(exc),file=sys.stderr,flush=True)
            if not args.follow:
                raise
        time.sleep(max(10,args.interval))


if __name__=='__main__':
    main()
