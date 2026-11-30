"""Four real shared-history Mistral forwards with allocator memory receipts in a fresh process."""
import argparse,json
from time import perf_counter_ns,monotonic_ns
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from run_k_fill import MANIFEST,CERT,Engine,GPU,LIB,ROLES,wsl,attach_k_model,native_checksum,bound_bytes,sha256_file,panel,write
from k_aux_device import PackedAux
from audit_anchor_wire import CAL
from harpq.k_requests import PANEL, next_input


@torch.inference_mode()
def run(a,engine_factory=Engine,monitor=None):
    if (not any(l.split()[4]==str(a.parent) and ' - tmpfs ' in l for l in Path('/proc/self/mountinfo').read_text().splitlines())
            or any(p.exists() for p in a.hidden) or sha256_file(a.lib)!=LIB):raise ValueError('source visibility')
    cert=json.loads(bound_bytes(a.cert,CERT,1<<20));m=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))
    if cert['manifest']!=MANIFEST or len(cert['hashes'])!=485:raise ValueError('not certified')
    wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    mapping={f'model.layers.{i}.{v}':f'blk.{i}.{k}.weight' for i in range(32) for k,v in ROLES.items()}
    row_index=getattr(a,'row',0)
    history=getattr(a,'fresh_history',None)
    digest,count=(PANEL,4) if history else (CAL,16)
    ids=panel(a.cal,digest,count)[row_index].tolist();cache=DynamicCache()
    wire=getattr(a,"wire",False)
    if wire:
        import sys
        from harpq.k_wire import validate_input
        validate_input(sys.stdin.buffer.read(4097),ids,history,a.horizon)
    def mem():
        torch.cuda.synchronize()
        return [torch.cuda.memory_allocated(),torch.cuda.max_memory_allocated(),
                torch.cuda.memory_reserved(),torch.cuda.max_memory_reserved()]
    torch.cuda.init();torch.cuda.reset_peak_memory_stats();start=mem()
    setup_start=perf_counter_ns()
    e=engine_factory(a.packs,m['index'],mapping,native_checksum(a.lib))
    aux_factory=PackedAux if a.mode=='packed' else None
    fused_head=getattr(a,"fused_head",False)
    if fused_head:
        from functools import partial
        if aux_factory is None:raise ValueError("fused vocabulary requires packed weights")
        aux_factory=partial(PackedAux,project=e.project)
    net,state,order=attach_k_model(a.packs,m,e,aux_factory)
    ready=mem();aux=e.traffic.copy();modules=(net.model.embed_tokens,net.lm_head)
    setup_ns=perf_counter_ns()-setup_start
    if monitor is not None:initial=monitor.scope();empty=e.occupancy()
    storage=[sum(v.nbytes for v in list(mod.parameters())+list(mod.buffers())) for mod in modules]
    sent=ids[:16];steps=[];rows=[]
    horizon=getattr(a,'horizon',4)
    if horizon not in ((8,48) if history else (4,32)):raise ValueError('unsupported request length')
    stop='horizon'
    if wire:print("READY",monotonic_ns(),flush=True)
    warm=None
    if getattr(a,"warm_span",None):
        from k_warm_capture import WarmCapture
        warm=WarmCapture(a.warm_span)
    for i in range(horizon):
        e.reset();state.names.clear();state.prefix='full'
        if warm:warm.before(i,e)
        if monitor is not None:
            io0=monitor.read_bytes();torch.cuda.synchronize();t0=perf_counter_ns()
        ret=net(input_ids=torch.tensor([sent],device='cuda'),use_cache=True,past_key_values=cache)
        if monitor is not None:
            token=int(ret.logits[0,-1].argmax().item());torch.cuda.synchronize()
            elapsed=perf_counter_ns()-t0;io1=monitor.read_bytes()
            if wire:print("TOKEN",i,sent[-1],token,monotonic_ns(),flush=True)
            if warm:warm.after(i,t0,t0+elapsed)
        if state.names!=order or ret.past_key_values is not cache:raise ValueError('incorrect decoder')
        kv=tuple(cache.key_cache)+tuple(cache.value_cache)
        if len(kv)!=64 or any(not a.is_cuda or a.shape!=(1,8,16+i,128) for a in kv):raise ValueError('bad KV')
        row=ret.logits[0,-1].cpu().numpy().copy();del ret
        steps.append(dict(input=sent[-1],count=len(sent),token=int(row.argmax()),kv=sum(v.nbytes for v in kv),
                          memory=mem(),traffic=e.traffic.copy()))
        if fused_head:
            steps[-1]["head"]=[net.lm_head.fused_calls,net.lm_head.expanded_rows,net.model.embed_tokens.fused_calls]
        if monitor is not None:
            if token!=steps[-1]['token']:raise ValueError('emission mismatch')
            steps[-1].update(ns=elapsed,io=[io0,io1],sources=e.sources.copy(),occupied=e.occupancy(),scope=monitor.scope())
        rows.append(row)
        if history:
            chosen,reason=next_input(history,steps[-1]['token'],ids[16+i])
            if reason and (history=='own' or i+1<horizon):
                stop=reason;break
            sent=[chosen]
        else:sent=[ids[16+i]]
    stats=[[mod.expanded_rows,mod.peak_rows] for mod in modules] if a.mode=='packed' else []
    final=mem();p=a.out/'scores.npy'
    if warm:warm.save(a.out/"warm.json")
    with p.open('xb') as f:np.save(f,np.stack(rows),allow_pickle=False)
    write(a.out/'run.json',dict(mode=a.mode,seal=MANIFEST,cert=CERT,cal=digest,gpu=GPU,idle=idle,
          start=start,ready=ready,final=final,aux=aux,storage=storage,steps=steps,rows=stats,scores=sha256_file(p),
          **(dict(history=history,stop=stop,prompt=ids[:16]) if history else {}),
          **(dict(initial=initial,empty=empty,setup_ns=setup_ns,slots=e.slots,row=row_index,gib=a.gib,extra=a.extra,
                  pid=monitor.pid,scope=monitor.path.name) if monitor is not None else {})))
    if not wire:print(a.mode,ready,final,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['dense','packed'])
    for n in ('parent','packs','cert','cal','lib','out'):p.add_argument(n,type=Path)
    p.add_argument('hidden',nargs=3,type=Path);p.add_argument('--row',type=int,choices=(0,1),default=0);a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
