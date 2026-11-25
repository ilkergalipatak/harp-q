"""Matched, cold single-request history verification on the two preregistered Mistral prompts."""
import argparse
from pathlib import Path
import subprocess
import sys

from budget_scope import run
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
    a=p.parse_args()
    if sha256_file(a.ids)!=UPPER_IDS or sha256_file(a.library)!=LIBS['helper']:
        raise ValueError('unbound input or release helper')
    if a.case:
        row,lane,rep=a.case;row=int(row)
        if (row,lane,rep) not in cases():raise ValueError('not a preregistered condition')
        run(argparse.Namespace(root=a.root,ids=a.ids,library=a.library,name=name(row,lane,rep),
            host_gib=2,arm='harp',cache_ram_mib=256,repaired_study=True,read_limit_pilot=True,
            compact_ram=True,sources='extent',sustained=True,phases=False,auth32_row=row,
            auth_workers='helper',opening='demand',history_verify=lane=='verify'))
        return
    if any((a.root/name(*c)).exists() for c in cases()):raise FileExistsError('retain already started samples')
    for row,lane,rep in cases():
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('another GPU client is active')
        subprocess.run(['systemd-run','--user','--quiet','--wait','--pipe','--working-directory='+str(Path.cwd()),
                        '-p','MemoryMax=2G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=300s',
                        '/usr/bin/env','PYTHONPATH=src:scripts',sys.executable,*sys.argv,
                        '--case',str(row),lane,rep],check=True)


if __name__=='__main__':main()
