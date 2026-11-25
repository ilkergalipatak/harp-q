"""Matched, cold single-request history verification on the two preregistered Mistral prompts."""
import argparse
from pathlib import Path
import subprocess
import sys

from budget_scope import run
from harpq.history_lookup import confirmation_cases
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS
from sustained_auth import LIBS


def cases():
    return [(row,lane,rep) for row in (7,31) for lane,rep in
            [('serial','A'),('verify','A'),('verify','B'),('serial','B')]]


def name(row,lane,rep):
    return f'verify32-r{row}-{lane}-{rep}'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','ids','library'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--case',nargs=3,metavar=('ROW','LANE','REP'))
    p.add_argument('--confirm-eight',action='store_true',help='run the separate fixed 16-process confirmation')
    a=p.parse_args()
    schedule=confirmation_cases() if a.confirm_eight else cases()
    if sha256_file(a.ids)!=UPPER_IDS or sha256_file(a.library)!=LIBS['helper']:
        raise ValueError('unbound input or release helper')
    if a.case:
        row,lane,rep=a.case;row=int(row)
        if (row,lane,rep) not in schedule:raise ValueError('not a preregistered condition')
        run(argparse.Namespace(root=a.root,ids=a.ids,library=a.library,name=name(row,lane,rep),
            host_gib=2,arm='harp',cache_ram_mib=256,repaired_study=True,read_limit_pilot=True,
            compact_ram=True,sources='extent',sustained=True,phases=False,auth32_row=row,
            auth_workers='helper',opening='demand',history_verify=lane=='verify'))
        return
    if any((a.root/name(*c)).exists() for c in schedule):raise FileExistsError('retain already started samples')
    failed=[]
    for row,lane,rep in schedule:
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('another GPU client is active')
        job=subprocess.run(['systemd-run','--user','--quiet','--wait','--pipe','--working-directory='+str(Path.cwd()),
                        '-p','MemoryMax=2G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=300s',
                        '/usr/bin/env','PYTHONPATH=src:scripts',sys.executable,*sys.argv,
                        '--case',str(row),lane,rep],check=not a.confirm_eight)
        if job.returncode:failed.append((row,lane,job.returncode))
    if failed:raise RuntimeError(f'failed samples (retained, not replaced): {failed}')


if __name__=='__main__':main()
