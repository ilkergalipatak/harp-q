"""Run offline phase workers serially. Invoke from the repository root."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import sys

from harpq.mixtral_phase import ARMS,ORDER
from harpq import mixtral_horizon as horizon
from harpq import mixtral_wsl as wsl


def main(a):
    out=a.root/'workers'
    env=dict(os.environ,PYTHONPATH='src:scripts',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    gpu=a.wsl_gpu
    if gpu is not None:
        if not a.long_decode:raise ValueError('WSL replication is for long decode only')
        env['CUDA_VISIBLE_DEVICES']=wsl.full_gpu(gpu)
    arms=horizon.ARMS if a.long_decode else ARMS
    jobs=[('bf16',0,'bf16'),*((m,p,f'{m}{p}') for p in arms for m in ('dense','trace'))]
    if not a.long_decode:
        if a.fast is None:raise ValueError('short timing study needs --fast')
        jobs.extend(('clock',p,f'clock{t}-{p}') for t,order in enumerate(ORDER) for p in order)
    def command(mode,p,name):
        cmd=[sys.executable,'scripts/mixtral_vo_worker.py',mode,str(p),'--out',out/name,
             '--package',a.package,'--phase-panel',a.panel,'--inputs',a.root/'inputs',
             '--library',a.fast if mode=='clock' else a.trace]
        if a.long_decode:cmd.append('--long-decode')
        if gpu:cmd.extend(['--wsl-gpu',gpu])
        if mode=='bf16':cmd.extend(['--shard',a.shard])
        return list(map(str,cmd))
    if a.plan:
        print(json.dumps([command(*job) for job in jobs]))
        return
    out.mkdir(mode=0o700)
    with (wsl.gpu_lock(gpu) if gpu else nullcontext()), (a.root/'workers.log').open('x',buffering=1) as log:
        for mode,p,name in jobs:
            if gpu:
                sample=wsl.check_idle(gpu)
                with (out/(name+'.gpu.json')).open('x') as f:json.dump(sample,f)
            elif subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip():
                raise RuntimeError('GPU occupied; not disturbing another process')
            print('starting',name,file=log)
            with (out/(name+'.stderr')).open('x') as err:
                subprocess.run(command(mode,p,name),env=env,stderr=err,check=True)
            print('completed',name,file=log)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--long-decode',action='store_true')
    p.add_argument('--wsl-gpu',type=wsl.full_gpu)
    p.add_argument('--plan',action='store_true',help='print exact commands without touching disk or opening a GPU')
    for k in ('root','package','panel','trace','fast','shard'):p.add_argument('--'+k,type=Path,required=k!='fast')
    main(p.parse_args())
