"""Twelve cold 2 GiB runs on the two preregistered inputs. No downloads or automatic retries."""
import argparse
from pathlib import Path
import subprocess
import sys

from harpq.integrity import sha256_file
from harpq.repaired_envelope import auth32_cases,auth32_name,UPPER_IDS
from budget_scope import run


LIBS={'serial':'6bd035907dc479456e5d1a76545a08aec704af83dc0d374c753abc6c743aecf4',
      'helper':'472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids','serial','helper'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case',nargs=3,metavar=('ROW','LANE','REP'))
    a=p.parse_args()
    if a.case:
        row,lane,rep=a.case;row=int(row);name=auth32_name(row,lane,rep)
        workers='helper' if lane=='helper' else 'serial'
        run(argparse.Namespace(root=a.root,ids=a.ids,library=getattr(a,workers),name=name,
            host_gib=2,arm='harp',cache_ram_mib=256,repaired_study=True,read_limit_pilot=True,
            compact_ram=True,sources='extent',sustained=True,phases=False,auth32_row=row,
            auth_workers=workers,opening='fast' if lane=='fast' else 'demand'))
        return
    if sha256_file(a.ids)!=UPPER_IDS or any(sha256_file(getattr(a,k))!=v for k,v in LIBS.items()):
        raise ValueError('unbound input or library')
    if any((a.root/auth32_name(*c)).exists() for c in auth32_cases()):
        raise FileExistsError('use fresh result names; do not overwrite or rerun existing samples')
    for row,lane,rep in auth32_cases():
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('another GPU client is active')
        subprocess.run(['systemd-run','--user','--quiet','--wait','--pipe','--working-directory='+str(Path.cwd()),
                        '-p','MemoryMax=2G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=300s',
                        '/usr/bin/env','PYTHONPATH=src:scripts',sys.executable,*sys.argv,
                        '--case',str(row),lane,rep],check=True)


if __name__=='__main__':main()
