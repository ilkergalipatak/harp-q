"""Independent all-layer, packed CUDA decode control. No dense reference weights or losses."""
import argparse
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import DirectEngine,attach_shared
from audit_qcompact import LIB
from audit_rank_budget import MANIFEST,read
from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_residency import expected_step
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import spans
from harpq.mistral_packing import native_checksum
from harpq.qresident import DirectRow,INDEX,ROWS,NAME
from harpq.qsmall import admission_limits
from qgroup_study import CRC,GPU,write
from score_ffn_floor import INPUT


@torch.inference_mode()
def run(a):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    ids=np.frombuffer(bound_bytes(a.inputs,INPUT,32768),'<i8').reshape(64,64)[a.row]
    ix=read(a.pack/'manifest.json',MANIFEST)['matrices'];plan={n:(1 if a.arm=='base' else 2) if n in NAMES else 4 for n in ix}
    if (sha256_file(a.kernel)!=LIB or sha256_file(a.lib)!=CRC or
            any((a.pack/f'{n}.{plan[n]}').exists() for n in NAMES)):raise ValueError('forbidden kernel or optional weight')
    gc,rc,cap=admission_limits(4);torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    e=DirectEngine(a.pack,ix,a.kernel,native_checksum(a.lib),plan=plan,gpu_bytes=gc-(8<<20),ram_bytes=rc-(8<<20))
    row_source=DirectRow(a.shared/NAME,bound_bytes(a.rowindex,INDEX,ROWS*32))
    logs=[];records=[]
    try:
        net,state,order,_,_=attach_shared(a.shared,ix,e,stream_input=True);state.prefix=plan;cache=DynamicCache()
        for lo,hi in spans():
            e.history.clear();e.sources.clear();state.names.clear()
            x=np.frombuffer(b''.join(row_source.read(int(t)) for t in ids[lo:hi]),'<u2').copy()
            y=net(inputs_embeds=torch.from_numpy(x).view(torch.bfloat16).cuda().float().view(1,hi-lo,4096),past_key_values=cache,use_cache=True)
            z=y.logits[0].cpu().numpy();f=sum(v[2] for v in e.history);h=sum(v[3] for v in e.history)
            if (state.names!=order or [v[:2] for v in e.history]!=[(n,plan[n]) for n in order] or
                    [f,h]!=expected_step(ix,plan,e.slots,bool(lo)) or
                    y.past_key_values is not cache or any(len(arr)!=32 or any(not t.is_cuda or t.shape!=(1,8,hi,128) for t in arr)
                                                          for arr in (cache.key_cache,cache.value_cache)) or
                    not np.isfinite(z).all() or z.shape!=(hi-lo,32000)):
                raise ValueError('graph, resident bytes, scores or KV drift')
            logs.append(z);records.append([lo,hi,f,h])
            if lo%8==0:print('positions',hi,flush=True)
        dest=a.out/'scores.npy'
        with dest.open('xb') as file:np.save(file,np.concatenate(logs))
        write(a.out/'result.json',dict(inputs=INPUT,manifest=MANIFEST,arm=a.arm,row=a.row,gpu=GPU,idle=idle,
              kernel=LIB,scope=cg.name,events=(cg/'memory.events').read_text(),host_peak=int((cg/'memory.peak').read_text()),
              gpu_peak=torch.cuda.max_memory_reserved(),slots=e.slots,steps=records,embedding_bytes=row_source.bytes,output=sha256_file(dest)))
    finally:row_source.close();e.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=('base','full'));p.add_argument('row',type=int,choices=(0,32))
    for n in ('inputs','pack','shared','rowindex','lib','kernel','out'):p.add_argument(n,type=Path)
    a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
