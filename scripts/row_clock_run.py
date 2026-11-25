"""Offline sustained latency study: external token clock, real public generation path."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from budget_scope import cgroup,cold_private,read_bytes,save
from embedding_row_pilot import LANES,LIB,WEIGHTS,require
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
from harpq.row_clock import PROMPTS,cases,clock_metrics

LIB_SHA='472a8840360225dbacfe3879aba54f70c174a47db15ac210db06dff2c451582d'


def worker(index,d,i):
    import numpy as np
    import torch
    from generate_packed import open_generator
    from harpq.request_stream import serve_prompts
    prompt,h,_,lane=cases()[i]
    cg=cgroup(h)
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','unexpected device')
    a=SimpleNamespace(model='mistral-repaired',prefix=2,assets=WEIGHTS.parent,library=LIB,budget=None,
        cache_mib=[LANES[lane],256 if h==2 else 1280],context_limit=128,max_new_tokens=32,prompt_rows=8,
        aligned_read_budget_bytes=4<<30,eligible_prefixes=[2,3],compact_ram=True,extent_reads=True,
        trusted_demand_sha256=DEMAND_TABLE,embedding_row_index=index if lane=='reinvest' else None)
    history=[];scores=[];summary=[];initial=read_bytes();at_last=[]
    def observe(x,y):
        require(x.is_cuda and y.is_cuda and y.dtype==torch.float32,'wrong score observation')
        history.append(x.detach());scores.append(y[0].detach())
    def publish(e):
        if e['event']=='token':
            print(e['position'],e['id'],flush=True)
            at_last.append(read_bytes()-initial)
        else:summary.append(e['result'])
    serve_prompts([PROMPTS[prompt]],lambda:open_generator(a,observe_forward=observe),publish,stream=True)
    # The collector has received the final token before model scores are copied to the CPU.
    raw=torch.cat(scores).cpu().numpy()
    require(len(summary)==1 and raw.shape[1]==32000 and np.isfinite(raw).all(),'invalid model output')
    with (d/'scores.npy').open('xb') as f:np.save(f,raw,allow_pickle=False)
    save(d/'model.json',dict(result=summary[0],inputs=[x[0].tolist() for x in history],
         scores=sha256_file(d/'scores.npy'),block_bytes_from_open=at_last,group=cg.name,
         gpu=torch.cuda.get_device_name(),torch_peak=torch.cuda.max_memory_allocated()))


def scope(index,d,i):
    _,h,_,_=cases()[i];cg=cgroup(h)
    require(sha256_file(index)==MISTRAL_INDEX and sha256_file(WEIGHTS/'receipt.json')==PACKAGE and
            sha256_file(LIB)==LIB_SHA,'wrong source')
    for name in ('pipe','logs'):(d/name).mkdir(mode=0o700)
    env=dict(os.environ,CUDA_MPS_PIPE_DIRECTORY=str(d/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(d/'logs'),
             CUDA_MPS_PINNED_DEVICE_MEM_LIMIT='0=2560M')
    subprocess.run(['nvidia-cuda-mps-control','-d'],env=env,check=True,timeout=20)
    try:
        check=subprocess.check_output([sys.executable,'-c','from budget_scope import witness;print(witness())'],
                                      env=env,text=True,timeout=45)
        probe=json.loads(check);require(probe==[0,2,0],'unenforced MPS limit')
        pages=cold_private(WEIGHTS,sorted(f for f in WEIGHTS.rglob('*') if f.is_file()))
        ipages=cold_private(index.parent,[index]);events=[]
        with (d/'stderr').open('xb') as err,(d/'tokens.jsonl').open('x') as log:
            start=time.monotonic_ns()
            with subprocess.Popen([sys.executable,__file__,'worker',str(index),str(d),str(i)],
                    env=env,stdout=subprocess.PIPE,stderr=err,text=True) as proc:
                for line in proc.stdout:
                    stamp=time.monotonic_ns();pos,tok=map(int,line.split())
                    events.append([pos,tok,stamp]);print(json.dumps(events[-1]),file=log,flush=True)
                rc=proc.wait()
            end=time.monotonic_ns()
    finally:subprocess.run(['nvidia-cuda-mps-control'],input='quit\n',env=env,text=True,check=True,timeout=30)
    mem=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    save(d/'scope.json',dict(i=i,case=list(cases()[i]),start=start,end=end,rc=rc,probe=probe,pages=pages,
         index_pages=ipages,peak=int((cg/'memory.peak').read_text()),oom=int(mem['oom']),group=cg.name,
         package=PACKAGE,index=MISTRAL_INDEX,lib=LIB_SHA,events=sha256_file(d/'tokens.jsonl')))
    require(rc==0 and not int(mem['oom']),'model worker failed; retained the cold trial')
    clock_metrics(start,events,json.loads((d/'model.json').read_bytes())['result']['token_ids'])


def panel(index,out):
    out.mkdir(mode=0o700)
    save(out/'plan.json',dict(cases=cases(),prompts=PROMPTS,source=subprocess.check_output(
        ['git','rev-parse','HEAD'],text=True).strip(),hardware=subprocess.check_output(
        ['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv'],text=True).strip()))
    for i,(_,h,_,_) in enumerate(cases()):
        require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
                                           text=True).strip(),'GPU in use; not disturbing another workload')
        d=out/f'case-{i:02d}';d.mkdir(mode=0o700)
        print(d.name,cases()[i],flush=True)
        subprocess.run(['systemd-run','--user','--wait','--collect','--pipe','--working-directory='+os.getcwd(),
            '-p',f'MemoryMax={h}G','-p','MemorySwapMax=0','-p','RuntimeMaxSec=420s','/usr/bin/env',
            'PYTHONPATH=src:scripts','HF_HUB_OFFLINE=1','CUBLAS_WORKSPACE_CONFIG=:4096:8',
            'OPENBLAS_NUM_THREADS=1','OMP_NUM_THREADS=2',sys.executable,__file__,'scope',str(index),str(d),str(i)],
            check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('panel','worker','scope'));p.add_argument('index',type=Path)
    p.add_argument('out',type=Path);p.add_argument('i',type=int,nargs='?');a=p.parse_args()
    if a.mode=='panel':panel(a.index.resolve(strict=True),a.out.resolve())
    else:
        require(a.i in range(len(cases())),'invalid trial')
        (scope if a.mode=='scope' else worker)(a.index,a.out,a.i)
