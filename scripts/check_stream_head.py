"""Compare two real, equal-precision Mistral generators in fresh Linux memory envelopes."""
import argparse
import json
from pathlib import Path
import time
from types import SimpleNamespace

from budget_scope import cgroup,cold_private,save,witness,read_bytes
from embedding_row_pilot import LIB,WEIGHTS,require
from harpq.direct_head import MISTRAL_HEAD_PROBE
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.repaired_envelope import DEMAND_TABLE,PACKAGE
from row_clock_run import LIB_SHA

CAP=4<<30
HEAD=250<<20
UNIT=59310080


def worker(a):
    import numpy as np
    import torch
    from generate_packed import open_generator
    cg=cgroup(a.host);probe=witness()
    require(sha256_file(WEIGHTS/'receipt.json')==PACKAGE and sha256_file(a.index)==MISTRAL_INDEX
            and sha256_file(LIB)==LIB_SHA and sha256_file(a.seal/'probe.json')==MISTRAL_HEAD_PROBE
            and torch.cuda.get_device_name()=='NVIDIA GeForce RTX 4090','wrong sources or device')
    pages=cold_private(WEIGHTS,sorted(f for f in WEIGHTS.rglob('*') if f.is_file()))
    pages+=cold_private(a.index.parent,[a.index])+cold_private(a.seal,[a.seal/n for n in ('head.safetensors','probe.json')])
    streamed=a.lane!='resident'
    options=SimpleNamespace(model='mistral-repaired',prefix=2,assets=WEIGHTS.parent,library=LIB,budget=None,
        cache_mib=[1152 if a.lane=='reinvest' else 704,256 if a.host==2 else 1280],context_limit=32,max_new_tokens=4,prompt_rows=8,
        aligned_read_budget_bytes=CAP if streamed else CAP-HEAD,eligible_prefixes=[2,3],compact_ram=True,extent_reads=True,
        trusted_demand_sha256=DEMAND_TABLE,embedding_row_index=a.index,spread_w6_layers=True,
        stream_output_head=a.seal if streamed else None)
    history=[];scores=[];tokens=[];times=[];free=[]
    def observe(x,y):
        require(x.is_cuda and y.is_cuda and y.dtype==torch.float32,'wrong CUDA tensors')
        history.append(x[0].tolist());scores.append(y[0].cpu().numpy())
        free.append(torch.cuda.mem_get_info()[0])
    def emit(i):
        tokens.append(i);times.append(time.monotonic()-start)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();initial=read_bytes();start=time.monotonic()
    with open_generator(options,observe_forward=observe) as infer:result=infer('The sky is',emit)
    data=np.concatenate(scores)
    require(data.shape==(7,32000) and np.isfinite(data).all() and result['token_ids']==tokens
            and len(tokens)==4 and history==[list(PROMPT_IDS),*[[i] for i in tokens[:-1]]]
            and data[3:].argmax(-1).tolist()==tokens,'incomplete full-model generation')
    with (a.out/'scores.npy').open('xb') as f:np.save(f,data,allow_pickle=False)
    peak=int((cg/'memory.peak').read_text());oom=int(dict(l.split() for l in (cg/'memory.events').read_text().splitlines())['oom'])
    require(pages and 0<peak<=a.host<<30 and not oom,'invalid memory envelope')
    save(a.out/'run.json',dict(host=a.host,lane=a.lane,result=result,history=history,group=cg.name,host_peak=peak,
         oom=oom,mps_probe=probe,package=PACKAGE,index=MISTRAL_INDEX,library=LIB_SHA,cold_pages=pages,
         torch_allocated_peak=torch.cuda.max_memory_allocated(),torch_reserved_peak=torch.cuda.max_memory_reserved(),
         cuda_free_samples=free,process_disk_bytes=read_bytes()-initial,time_to_tokens_s=times,
         torch=torch.__version__,cuda=torch.version.cuda,scores=sha256_file(a.out/'scores.npy')))


def audit(out):
    import numpy as np
    reports={}
    for host in (2,4):
        lanes={};vectors={};records={}
        for lane in ('resident','stream'):
            d=out/f'h{host}-{lane}';rec=json.loads((d/'run.json').read_bytes());r=rec['result']
            require((rec['lane'],rec['host'],rec['package'],rec['index'],rec['library'])==(lane,host,PACKAGE,MISTRAL_INDEX,LIB_SHA)
                    and rec['mps_probe']==[0,2,0] and not rec['oom'] and rec['cold_pages']>0
                    and 0<rec['host_peak']<=host<<30 and sha256_file(d/'scores.npy')==rec['scores'],'invalid evidence')
            h=HEAD if lane=='stream' else 0;limit=CAP-HEAD+h
            require(r['aligned_read_budget_bytes']==limit and r['cache_mib']==[704,256 if host==2 else 1280]
                    and len(r['read_steps'])==4 and len(r['token_ids'])==4 and rec['history']==
                    [list(PROMPT_IDS),*[[i] for i in r['token_ids'][:-1]]],'wrong budget or history')
            for j,(s,ids) in enumerate(zip(r['read_steps'],rec['history'],strict=True)):
                pages={p for i in ids for p in range((104+16384*i)//4096,(103+16384*(i+1))//4096+1)}
                rows=len(pages)*4096;base=3795845120 if not j else 2906316800 if host==2 else 1897922560
                n=min(32,(CAP-HEAD-base-rows)//UNIT)
                order=sorted(range(32),key=lambda i:f'{i:05b}'[::-1])
                quotes=[base+(i-1)*32*UNIT for i in range(4)]
                require(s['w6_layers']==sorted(order[:n]) and s['quotes']==quotes
                        and s['combined_quotes']==[q+h+rows for q in quotes]
                        and s['completed']==s['charged']==s['packet_quote']==base+n*UNIT
                        and s['row_io']==dict(charged=rows,quoted=rows,returned=rows)
                        and s['combined_charged']==base+n*UNIT+rows+h<=limit
                        and not s['fallback_projections'],'wrong layer choice or source charges')
                if h:require(s['head_io']==dict(quoted=h,charged=h,returned=h,verified_slabs=250),'wrong direct output reads')
                else:require('head_io' not in s,'resident control charged for head')
            if h:require(r['output_head']==dict(probe_sha256=MISTRAL_HEAD_PROBE,open_header_bytes=4096,h2d_bytes=4*h,
                    resident_matrix_bytes=0,aligned_submitted_bytes=4*h,gpu_weight_scratch_bytes=3<<20),'wrong head transfers')
            else:require('output_head' not in r,'resident path mislabeled')
            data=np.load(d/'scores.npy',allow_pickle=False)
            require(data.dtype==np.float32 and data.shape==(7,32000) and np.isfinite(data).all()
                    and data[3:].argmax(-1).tolist()==r['token_ids'],'wrong vocabulary or tokens')
            vectors[lane]=data;records[lane]=rec
            lanes[lane]=dict(report=sha256_file(d/'run.json'),scores=rec['scores'],host_peak=rec['host_peak'],
                torch_allocated_peak=rec['torch_allocated_peak'],torch_reserved_peak=rec['torch_reserved_peak'],
                process_disk_bytes=rec['process_disk_bytes'],time_to_tokens_s=rec['time_to_tokens_s'],limit=limit,
                layers=[len(s['w6_layers']) for s in r['read_steps']],charged=[s['combined_charged'] for s in r['read_steps']])
        gold=vectors['resident'];actual=vectors['stream']
        require(np.allclose(actual,gold,rtol=.002,atol=.002) and np.array_equal(actual.argmax(-1),gold.argmax(-1)),
                'full vocabulary scores or greedy decisions diverged')
        saved=lanes['resident']['torch_allocated_peak']-lanes['stream']['torch_allocated_peak']
        require(saved>=450<<20,'less than 450 MiB reduction in peak allocated Torch memory')
        reports[host]=dict(lanes=lanes,tokens=records['stream']['result']['token_ids'],max_abs=float(abs(actual-gold).max()),
                           peak_allocated_saved=saved,positions=len(actual))
    save(out/'audit.json',reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['worker','audit'])
    p.add_argument('out',type=Path);p.add_argument('--index',type=Path);p.add_argument('--seal',type=Path)
    p.add_argument('--host',type=int,choices=(2,4));p.add_argument('--lane',choices=['resident','stream','reinvest'])
    a=p.parse_args()
    if a.mode=='worker':worker(a)
    else:audit(a.out)
