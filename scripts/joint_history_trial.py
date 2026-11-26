"""Cold, capped public-CLI trials; compare history on/off with the same second-stage RAM policy."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

from embedding_row_pilot import require
from mlp_stream_pilot import bound
from mlp_text_check import generate
from second_ram_study import identity, scoped_process

CASES={'repeat':('one two three, one two three, one two',8),'plain':('The sky is',4)}
CONTROL='96c400c2a52e1c5d4e273d75580fa1f15380fe4e90e3cf4f529153b9b1647f9c'


def main(a):
    from joint_history_inputs import frozen
    cases=frozen(a.natural)[0] if a.natural else CASES
    opts=['--natural',*a.natural] if a.natural else []
    lib,build=identity(a.root)
    bound(a.root/'text/audit.json',CONTROL)
    if a.mode=='compute':
        return generate(a,trial_library=(lib,build['binary']),second_ram=True,
                        request=(*cases[a.case],a.lane=='verify'))
    child=[sys.executable,str(Path(__file__).resolve()),'compute',a.root,a.out,a.matched,a.index,a.seal]
    if a.mode=='scope':
        return scoped_process(a.out,child+['--host',str(a.host),'--case',a.case,'--lane',a.lane,*opts])
    repo=Path(__file__).resolve().parents[1]
    env=dict(PYTHONPATH=f'{repo}/src:{repo}/scripts',HF_HUB_OFFLINE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    os.umask(0o077);a.out.mkdir(mode=0o700)
    for h in ((2,) if a.natural else (2,4)):
        for i,case in enumerate(cases):
            for lane in (('serial','verify') if (h==2)==(i==0) else ('verify','serial')):
                require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip(),'GPU busy')
                d=a.out/f'h{h}-{case}-{lane}';d.mkdir();print(d.name,flush=True)
                subprocess.run(['systemd-run','--user','--wait','--collect','--pipe','--expand-environment=no',
                    *(f'--setenv={k}={v}' for k,v in env.items()),'-p',f'MemoryMax={h}G','-p','MemorySwapMax=0',
                    f'--working-directory={repo}',*child[:2],'scope',a.root,d,a.matched,a.index,a.seal,
                    '--host',str(h),'--case',case,'--lane',lane,*opts],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=('run','scope','compute'))
    for k in ('root','out','matched','index','seal'):p.add_argument(k,type=Path)
    p.add_argument('--natural',nargs=2,metavar=('MANIFEST','SHA256'))
    p.add_argument('--host',type=int,choices=(2,4));p.add_argument('--case')
    p.add_argument('--lane',choices=('serial','verify'));main(p.parse_args())
