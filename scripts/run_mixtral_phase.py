"""Run offline phase workers serially. Invoke from the repository root."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from harpq.mixtral_phase import ARMS,ORDER


def main(a):
    out=a.root/'workers'
    out.mkdir(mode=0o700)
    env=dict(os.environ,PYTHONPATH='src:scripts',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    jobs=[('bf16',0,'bf16'),*((m,p,f'{m}{p}') for p in ARMS for m in ('dense','trace')),
          *(('clock',p,f'clock{t}-{p}') for t,order in enumerate(ORDER) for p in order)]
    with (a.root/'workers.log').open('x',buffering=1) as log:
        for mode,p,name in jobs:
            if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():
                raise RuntimeError('GPU occupied; not disturbing another process')
            print('starting',name,file=log)
            cmd=[sys.executable,'scripts/mixtral_vo_worker.py',mode,str(p),'--out',out/name,
                 '--package',a.package,'--phase-panel',a.panel,'--inputs',a.root/'inputs',
                 '--library',a.fast if mode=='clock' else a.trace]
            if mode=='bf16':cmd.extend(['--shard',a.shard])
            with (out/(name+'.stderr')).open('x') as err:
                subprocess.run(cmd,env=env,stderr=err,check=True)
            print('completed',name,file=log)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','package','panel','trace','fast','shard'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
