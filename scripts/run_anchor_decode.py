"""Single-policy, four-token native KV generation or independent full-history dense packet oracle."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from harpq import mixtral_wsl as wsl
from harpq.anchor_allocation import load_table
from harpq.anchor_decode_check import step_inputs
from harpq.anchor_residency import expected_step
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.mistral_spec import PROMPT_IDS
from anchor_device import DirectEngine,attach_shared
from harpq.anchor_shared import SHARED
from audit_anchor_confirmation import check_table,MANIFEST
from run_anchor_allocation import Mapped,write
from score_mistral_anchor import attach_model
from screen_mistral_gram import GPU,LIB,check

QUALITY='de9edb0e12711b9f45637f42b15b5ed09598aba808f703eefda79792dea65692'


def proc_reads():
    return int(dict(s.split(':') for s in Path('/proc/self/io').read_text().splitlines())['read_bytes'])


def scope(gib):
    path=next(s[3:] for s in Path('/proc/self/cgroup').read_text().splitlines() if s.startswith('0::'))
    p=Path('/sys/fs/cgroup')/path.lstrip('/')
    check(p.name.startswith('run-') and int((p/'memory.max').read_text())==gib<<30 and
          (p/'memory.swap.max').read_text().strip()=='0','missing verified RAM scope')
    return dict(name=p.name,limit=gib<<30,swap_limit=0,peak=int((p/'memory.peak').read_text()),
                events={k:int(v) for k,v in [l.split() for l in (p/'memory.events').read_text().splitlines()]})


@torch.inference_mode()
def run(a):
    native=a.mode=='native';idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    initial=scope(a.gib) if native else None
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    verdict=json.loads(bound_bytes(a.quality,QUALITY,65536));check(verdict['verdict']['advance'],'quality gate')
    index=json.loads(bound_bytes(a.packs/'manifest.json',MANIFEST,1<<20))['matrices']
    t=bound_bytes(a.table,verdict['tables']['chosen'],224)
    bill=check_table(index,t,4,1);check(bill==verdict['bill'],'invalid projection inventory')
    plan=load_table(index,t);check(sha256_file(a.crc)==LIB,'wrong CRC library')
    crc=native_checksum(a.crc);a.out.mkdir(mode=0o700)
    if native:
        witness=json.loads(a.kernel.read_bytes())
        check(witness['library']==sha256_file(a.fused) and witness['gpu']==GPU and
              [(r['depth'],r['tokens']) for r in witness['rows']]==[(i,j) for i in range(1,5) for j in [1,4]],
              'GPU differential proof absent')
        engine=DirectEngine(a.packs,index,a.fused,crc,plan=plan,
                            gpu_bytes=a.gpu_cache_mib<<20,ram_bytes=a.ram_cache_mib<<20)
    else:engine=Mapped(a.packs,index,crc)
    hidden=None
    if native:
        # These are private empty tmpfs mounts in this process's namespace;
        # neither original package is removed, renamed, or modified on the host.
        hidden=[str(p) for p in a.hidden]
        mounts=Path('/proc/self/mountinfo').read_text().splitlines()
        check(len(set(hidden))==2 and all(any(l.split()[4]==p and ' - tmpfs ' in l for l in mounts)
              and not list(Path(p).iterdir()) for p in hidden),'source shards not isolated')
        net,state,order,shared,dev_shared=attach_shared(a.model,index,engine)
    else:net,state,order,shared,dev_shared=attach_model(a.model,index,engine)
    prompt=list(PROMPT_IDS);hist=prompt.copy();cache=DynamicCache() if native else None
    steps=[];state.prefix=plan;previous=None
    for i in range(4):
        state.names.clear()
        if native:engine.history.clear();engine.sources.clear()
        else:engine.read=engine.payload=engine.proof_d2h=0
        sent=step_inputs(hist,i,native)
        ids=torch.tensor([sent],device='cuda',dtype=torch.int64)
        io=proc_reads();y=net(input_ids=ids,past_key_values=cache,use_cache=native)
        logits=y.logits[0].contiguous().cpu().numpy()
        check(state.names==order and logits.shape==(len(sent),32000) and np.isfinite(logits).all(),'graph/score shape')
        reads=proc_reads()-io;kvbytes=0;traffic=None
        if native:
            arrays=tuple(cache.key_cache)+tuple(cache.value_cache)
            check(y.past_key_values is cache and len(arrays)==64 and
                  all(v.device==ids.device and v.shape==(1,8,len(hist),128) and v.dtype==torch.float32 for v in arrays),
                  'KV left GPU or history length drift')
            if previous is not None:
                check(all(torch.equal(v[:,:,:-1],old) for v,old in zip(arrays,previous,strict=True)),'prior KV changed')
            previous=tuple(v.clone() for v in arrays);kvbytes=sum(v.nbytes for v in arrays)
            traffic=engine.history.copy()
            check([v[0] for v in traffic]==order and all(v[1]==plan[v[0]] for v in traffic) and
                  [sum(v[j] for v in traffic) for j in (2,3)]==expected_step(index,plan,engine.slots,i>0),
                  'wrong direct reads, prefix fallback or H2D')
        else:check(y.past_key_values is None and [engine.read,engine.payload]==bill,'oracle mismatch')
        token=int(logits[-1].argmax());p=a.out/f'{i}.npy';np.save(p,logits,allow_pickle=False)
        steps.append(dict(inputs=sent,history=hist.copy(),token=token,logits=sha256_file(p),kv_bytes=kvbytes,
                          calls=len(order),traffic=traffic,process_read_bytes=reads,
                          sources=list(engine.sources) if native else None))
        hist.append(token);print(a.mode,i,token,flush=True)
        if token==2:break
    result=dict(mode=a.mode,quality=QUALITY,table=verdict['tables']['chosen'],manifest=MANIFEST,
                gpu=GPU,idle=idle,steps=steps,scope_start=initial,scope_end=scope(a.gib) if native else None,
                shared=shared,shared_device=dev_shared,torch_reserved_peak=torch.cuda.max_memory_reserved(),
                buffers=([engine.reader.raw.nbytes,engine.host.nbytes,engine.device.nbytes] if native else None),
                library=(sha256_file(a.fused) if native else None),shared_manifest=(SHARED if native else None),
                hidden_sources=hidden,residency=(dict(slots=engine.slots,limits_mib=[a.gpu_cache_mib,a.ram_cache_mib],
                allocated={k:v.nbytes for k,v in engine.pools.items()}) if native else None))
    write(a.out/'result.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for mode in ('native','oracle'):
        q=sub.add_parser(mode)
        for k in ['model','packs','quality','table','crc','out']+(['fused','kernel'] if mode=='native' else []):
            q.add_argument(k,type=Path)
        if mode=='native':
            q.add_argument('gib',type=int,choices=(2,4))
            q.add_argument('hidden',type=Path,nargs=2)
            q.add_argument('--gpu-cache-mib',type=int,default=0)
            q.add_argument('--ram-cache-mib',type=int,default=0)
    with wsl.gpu_lock(GPU):run(p.parse_args())
