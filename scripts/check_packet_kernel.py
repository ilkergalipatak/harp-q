"""Matched single-stage kernel study: actual streamed Mistral, not whole resident matrices."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
from statistics import median
import time
from types import SimpleNamespace

from budget_scope import cgroup,cold_private,save,witness
from embedding_row_pilot import WEIGHTS,require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE

PRIOR='b9034b1786b8a775d7662de4e8c8f76f4a6489c0bc55832cc9838d54a831491a'
DENSE='2dc168999b22eaccb0bc167c12fe8c2bfefd7e3f2eecd4d3ba4c482402447e15'
ORDER=('generic','canonical','canonical','generic')


def check_kernels(rows,candidate,expected):
    wanted='CanonicalPacketKernel' if candidate else 'ProgressiveGemvKernel'
    require(len(rows)==1,'missing, mixed or ambiguous packet dispatch')
    name,gx,gy,gz,bx,by,bz,pid,device,ctx,count,total=rows[0]
    require((name,gx,gy,gz,bx,by,bz)==(wanted,128,1,1,256,1,1) and pid>0 and device>=0 and ctx>0
            and count==expected and total>0,'wrong packet kernel, geometry or invocation count')
    return total


def paired(series,threshold):
    require(tuple(k for k,_ in series)==ORDER and all(v>0 for _,v in series),'missing crossover pair')
    a,b,c,d=[v for _,v in series];delta=[1-b/a,1-c/d]
    return dict(reductions=delta,both_pass=min(delta)>=threshold)


def device(sql,candidate):
    with closing(sqlite3.connect(sql.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        rows=db.execute('''SELECT s.value,gridX,gridY,gridZ,blockX,blockY,blockZ,globalPid,deviceId,contextId,
                    count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                    WHERE s.value IN ('CanonicalPacketKernel','ProgressiveGemvKernel') GROUP BY 1,2,3,4,5,6,7,8,9,10''').fetchall()
    return check_kernels(rows,candidate,35328)


def worker(a):
    import numpy as np
    import torch
    from generate_packed import open_generator
    profile=a.study=='device'
    cg=None if profile else cgroup(a.host)
    probe=None if profile else witness()
    require(torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090' and sha256_file(a.index)==MISTRAL_INDEX and
        sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(a.seal/'probe.json')==MISTRAL_HEAD_PROBE and
        sha256_file(a.prior/'audit.json')==PRIOR and sha256_file(a.prior/'dense.json')==DENSE,'wrong inputs')
    prior=json.loads((a.prior/'audit.json').read_bytes())[str(a.host)]
    ref=a.prior/f'h{a.host}-reinvest'/'run.json'
    require(sha256_file(ref)==prior['report'],'wrong previous run')
    old=json.loads(ref.read_bytes())
    options=SimpleNamespace(model='mistral-repaired',prefix=2,assets=WEIGHTS.parent,library=a.library,budget=None,
        cache_mib=[1152,256 if a.host==2 else 1280],context_limit=32,max_new_tokens=4,prompt_rows=8,
        aligned_read_budget_bytes=4<<30,eligible_prefixes=[2,3],compact_ram=True,extent_reads=True,
        trusted_demand_sha256=DEMAND_TABLE,embedding_row_index=a.index,spread_w6_layers=True,stream_output_head=a.seal)
    pin=sha256_file(a.library)
    pages=cold_private(WEIGHTS,sorted(f for f in WEIGHTS.rglob('*') if f.is_file()))
    pages+=cold_private(a.index.parent,[a.index])+cold_private(a.seal,[a.seal/n for n in ('head.safetensors','probe.json')])
    scores=[];history=[];times=[];tokens=[];clocks=[]
    def clock_sample():
        return subprocess.check_output(['nvidia-smi','--query-gpu=clocks.sm,clocks.mem','--format=csv,noheader,nounits'],
                                       text=True).strip()
    def observe(x,y):
        if profile and len(scores)==1:
            torch.cuda.synchronize();torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStop());clocks.append(clock_sample())
        history.append(x[0].tolist());scores.append(y[0].cpu().numpy())
        if profile and len(scores)==1:
            torch.cuda.synchronize();clocks.append(clock_sample());torch.cuda.check_error(torch.cuda.cudart().cudaProfilerStart())
    def emit(i):
        times.append(time.monotonic_ns()-start);tokens.append(i)
    torch.cuda.synchronize();start=time.monotonic_ns()
    with open_generator(options,observe_forward=observe) as infer:result=infer('The sky is',emit)
    raw=np.concatenate(scores)
    with (a.out/'scores.npy').open('xb') as f:np.save(f,raw,allow_pickle=False)
    require(pin==sha256_file(a.library) and tokens==result['token_ids'] and result==old['result'] and history==old['history']
            and sha256_file(a.out/'scores.npy')==old['scores']==prior['scores'] and pages>0,'changed scores or traffic')
    peak=int((cg/'memory.peak').read_text()) if cg else None
    if cg:require(0<peak<=a.host<<30 and dict(line.split() for line in (cg/'memory.events').read_text().splitlines())['oom']=='0',
                  'invalid host envelope')
    save(a.out/'run.json',dict(mode=a.study,arm=a.arm,library=pin,host=a.host,host_peak=peak,probe=probe,
         tokens=tokens,scores=old['scores'],prior=prior['report'],time_to_tokens_ns=times,torch=torch.__version__,
         cuda=torch.version.cuda,cold_pages=pages,range_edge_clocks_mhz=clocks))


def audit(path):
    builds={key:sha256_file(path/key/'native/cuda/libharpq_torch_projection.so') for key in ORDER}
    require(len(set(builds.values()))==2,'identical builds')
    panels={}
    for mode,h in [('device',4),('clock',2),('clock',4)]:
        runs=[];series=[];first=[];last=[]
        for i,arm in enumerate(ORDER):
            d=path/f'{mode}{h}-{i}';r=json.loads((d/'run.json').read_bytes())
            require((r['mode'],r['host'],r['arm'],r['library'])==(mode,h,arm,builds[arm])
                    and (r['probe'] is None if mode=='device' else r['probe']==[0,2,0])
                    and r['scores']==sha256_file(d/'scores.npy'),'mismatched run')
            times=r['time_to_tokens_ns'];require(len(times)==4 and all(x<y for x,y in zip([0]+times,times)),'bad clock')
            value=device(d/'trace.sqlite',arm=='canonical') if mode=='device' else median(y-x for x,y in zip(times,times[1:]))
            runs.append(dict(arm=arm,value_ns=value,report=sha256_file(d/'run.json'),
                **(dict(sqlite=sha256_file(d/'trace.sqlite'),clocks=r['range_edge_clocks_mhz']) if mode=='device' else dict(first_ns=times[0],last_ns=times[-1]))))
            series.append((arm,value));first.append((arm,times[0]));last.append((arm,times[-1]))
        panels[f'{mode}{h}']=dict(runs=runs,**paired(series,.15 if mode=='device' else .05))
        if mode=='clock':panels[f'{mode}{h}'].update(first=paired(first,.05),last=paired(last,.05))
    save(path/'audit.json',dict(builds=builds,prior=PRIOR,dense=DENSE,panels=panels))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','audit'])
    p.add_argument('out',type=Path);p.add_argument('--host',type=int,choices=[2,4]);p.add_argument('--study',choices=['clock','device'])
    p.add_argument('--arm',choices=set(ORDER));p.add_argument('--library',type=Path);p.add_argument('--prior',type=Path)
    p.add_argument('--index',type=Path);p.add_argument('--seal',type=Path);a=p.parse_args()
    if a.mode=='worker':worker(a)
    else:audit(a.out)
