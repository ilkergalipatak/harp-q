"""Eight cold hybrid controls; use the pinned binary at build/sustained-control."""
import argparse
from pathlib import Path
import subprocess
import sys

from budget_scope import run
from harpq.cross_engine import cases, name, DRIVER
from harpq.integrity import sha256_file
from harpq.repaired_envelope import UPPER_IDS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','ids'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--case',nargs=3,metavar=('ROW','ARM','REP'))
    a=p.parse_args()
    exe=Path(__file__).resolve().parents[1]/'build/sustained-control'
    if sha256_file(exe)!=DRIVER or sha256_file(a.ids)!=UPPER_IDS:raise ValueError('wrong driver or inputs')
    if a.case:
        row,arm,rep=a.case;row=int(row)
        run(argparse.Namespace(root=a.root,ids=a.ids,name=name(row,arm,rep),arm=arm,auth32_row=row,
            host_gib=2,cache_ram_mib=256,repaired_study=True,read_limit_pilot=False,
            compact_ram=False,sources=None,sustained=True,phases=False))
        return
    from score_llama_control import GGUF,Q6
    for path,digest in [('fixtures/q4.gguf',GGUF),('mistral-q6_k.gguf',Q6)]:
        if sha256_file(a.root/path)!=digest:raise ValueError('wrong model: '+path)
    if any((a.root/name(*c)).exists() for c in cases()):raise FileExistsError('existing trial; no automatic retry')
    for row,arm,rep in cases():
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('another GPU client is active')
        subprocess.run(['systemd-run','--user','--quiet','--wait','--pipe','--working-directory='+str(Path.cwd()),
                        '-p','MemoryMax=2G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=300s',
                        '/usr/bin/env','PYTHONPATH=src:scripts',sys.executable,*sys.argv,
                        '--case',str(row),arm,rep],check=True)


if __name__=='__main__':main()
