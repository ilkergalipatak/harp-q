"""36 prespecified cold Mistral runs. Times and failed samples are not replaced."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from audit_memory_envelope import bound,read
from budget_scope import run,save
from harpq.blind_dense import PROMPTS,PROTOCOL,run_name,schedule
from harpq.cross_engine import DRIVER
from harpq.repaired_envelope import case,PACKAGE,CONTROL
from score_llama_control import GGUF
from sustained_auth import LIBS


def main(a):
    inputs=a.inputs
    protocol=read(bound(inputs/'protocol.json',PROTOCOL));ids=bound(inputs/'prompts.npy',PROMPTS)
    if protocol['prompts']!=PROMPTS or protocol['order']!=[list(t) for t in schedule()]:
        raise ValueError('different frozen panel')
    if a.trial:
        i,h=map(int,a.trial[:2]);k=a.trial[2];name=run_name(i,h,k)
        arm='q4' if k=='q4' else 'harp';_,ram,native=case(h,arm)
        run(argparse.Namespace(root=a.harp if native else a.gguf,ids=ids,blind_row=i,name=name,
              library=a.library,arm=arm,host_gib=h,cache_ram_mib=ram,read_limit_pilot=native,repaired_study=True,
              compact_ram=native,sources='extent' if native else None,sustained=True,phases=False,
              auth_workers='helper' if native else None,opening='demand' if native else None,history_verify=k=='verify'))
        return
    exe=Path(__file__).resolve().parents[1]/'build/sustained-control'
    bound(exe,DRIVER);bound(a.library,LIBS['helper']);bound(a.gguf/'fixtures/q4.gguf',GGUF)
    for root in (a.harp,a.gguf):
        bound(root/'fixtures/full/receipt.json',PACKAGE);bound(root/'prefix-control',CONTROL)
    if any(((a.gguf if k=='q4' else a.harp)/run_name(i,h,k)).exists() for i,h,k in schedule()):
        raise FileExistsError('retain previous samples; refusing to restart the panel')
    a.ledger.mkdir(mode=0o700)
    for i,h,k in schedule():
        name=run_name(i,h,k)
        if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
            raise RuntimeError('GPU occupied; never disturb another job')
        save(a.ledger/(name+'.start'),dict(row=i,host=h,lane=k))
        proc=subprocess.run(['systemd-run','--user','--quiet','--wait','--pipe','--working-directory='+os.getcwd(),
              '-p',f'MemoryMax={h}G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=360s',
              '/usr/bin/env','PYTHONPATH=src:scripts',sys.executable,*sys.argv,'--trial',str(i),str(h),k])
        save(a.ledger/(name+'.end'),dict(rc=proc.returncode))
        print(name,'exit',proc.returncode,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('harp','gguf','library','inputs','ledger'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--trial',nargs=3);main(p.parse_args())
