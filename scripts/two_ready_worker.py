"""One isolated model, two ready prompts; emit tokens before evidence serialization."""
import json,os,sys,time
from unittest.mock import patch
import numpy as np
import torch
from transformers.cache_utils import DynamicCache
from anchor_device import attach_shared
from budget_scope import cgroup,read_bytes
from harpq.anchor_residency import expected_step
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qresident import DirectRow,NAME,INDEX,ROWS,capacity
from harpq.two_ready import decode_pair,Lanes,per_lane
from qcompact_oracle import setup,save
from qswap_wire import MANIFEST,MAP,PACKAGE,GPU,PROBE,write
from two_ready_model import LaneKV,ReadyProjector,mistral,split_attention


def run(a,Packed):
    if (a.host_gib not in (2,4) or a.wiki.exists() or a.play.exists() or a.placement!='row' or
            a.mode!='scan' or a.budget!='small' or not a.micro or not a.leaf_queue or torch.get_num_threads()!=8):
        raise ValueError('requires the isolated eight-thread admitted worker')
    mc1=bool(a.mc1_down_kernel)
    cg=cgroup(a.host_gib)
    if a.delay_second:
        from harpq.mc1_delayed import LateLanes,ack,receive
        if not mc1 or a.pair_norm_probe:raise ValueError('unregistered late admission')
        from harpq.mc1_mixed_position import MixedPosition
        first=receive(sys.stdin,0);requests=(MixedPosition if a.mixed_position else LateLanes)(first)
        print(ack(0,first),time.monotonic_ns(),flush=True)
    else:requests=Lanes(decode_pair(sys.stdin.read(1024)),horizon=4 if mc1 else 16)
    idle,layers,idx,maps=setup(a);_,_,cap=capacity('small','row')
    torch.cuda.set_per_process_memory_fraction(cap/torch.cuda.get_device_properties(0).total_memory)
    e=Packed(a,idx,layers,maps);rows=DirectRow(a.shared/NAME,bound_bytes(a.row_index,INDEX,ROWS*32))
    try:
        proj=ReadyProjector(e);net,state,order,_,shared=attach_shared(a.shared,idx,proj,stream_input=True)
        state.prefix=e.baseplan;caches=[DynamicCache(),DynamicCache()]
        head=net.lm_head.forward;logits=[[],[]];choices=[[],[]];steps=[];norm_probe=[]
        names={id(m):n for n,m in net.named_modules() if isinstance(m,mistral.MistralRMSNorm)}
        if len(names)!=65:raise ValueError('wrong trained norm inventory')
        original=mistral.MistralRMSNorm.forward
        def lane_norm(module,x):
            out=per_lane(x,lambda v:original(module,v),torch.cat)
            if a.pair_norm_probe and len(x)==2 and all(len(t)==1 for t in requests.tokens):
                other=original(module,x)
                norm_probe.append([names[id(module)],int((out.view(torch.int32)!=other.view(torch.int32)).sum()),
                                   float((out-other).abs().max())])
            return out
        if net.config._attn_implementation!='eager':raise ValueError('unregistered attention path')
        with patch.object(mistral,'eager_attention_forward',split_attention(mistral.eager_attention_forward)), \
             patch.object(mistral.MistralRMSNorm,'forward',lane_norm), \
             patch.object(net.lm_head,'forward',lambda h:torch.cat([head(a) for a in h.split(1)])):
            torch.cuda.synchronize();print('READY',time.monotonic_ns(),flush=True)
            while active:=requests.next(a.two_ready):
                idxs=[i for i,_ in active];count=len(active[0][1])
                proj.start();state.names.clear();before=rows.bytes;io=read_bytes()
                if mc1:e.down_calls.clear()
                ids=[v for _,v in active]
                z=np.frombuffer(b''.join(rows.read(t) for v in ids for t in v),dtype='<u2').copy()
                x=torch.from_numpy(z).view(torch.bfloat16).cuda().float();geometry=None
                if a.mixed_position and len(active)==2:
                    from harpq.mc1_unpadded import forward
                    from harpq.mc1_mixed_position import check_layers
                    widths=list(map(len,ids))
                    xs=[u.unsqueeze(0) for u in x.reshape(-1,4096).split(widths)]
                    def project(module,lanes):
                        state.names.append(module.name)
                        return proj.project_lanes(module.name,lanes,state.prefix)
                    scores,geometry=forward(net,project,xs,[caches[i] for i in idxs])
                    check_layers(geometry,widths,[caches[i].get_seq_length() for i in idxs])
                    predicted=torch.stack([s[-1] for s in scores]).argmax(-1).tolist()
                else:
                    kv=LaneKV([caches[i] for i in idxs])
                    y=net(inputs_embeds=x.reshape(len(active),count,4096),past_key_values=kv,use_cache=True)
                    if y.past_key_values is not kv:raise ValueError('cache replacement')
                    scores=y.logits;predicted=scores[:,-1].argmax(-1).tolist()
                if state.names!=order or set(proj.records)!=set(range(32)):
                    raise ValueError('wrong graph or KV')
                for i,t in zip(idxs,predicted,strict=True):
                    requests.accept(i,t);print('TOKEN',i,len(requests.tokens[i])-1,t,time.monotonic_ns(),flush=True)
                base=list(map(sum,zip(*[v[2:] for v in e.base.history])))
                if base!=expected_step(e.mats,e.baseplan,e.base.slots,bool(steps)):raise ValueError('wrong mandatory bill')
                trace=[];lengths=[]
                for j,i in enumerate(idxs):
                    logits[i].extend(scores[j].cpu().numpy().copy())
                    rec=[proj.records[l][j] for l in range(32)]
                    choices[i].extend(np.stack([p[0] for p in rec],axis=1))
                    trace.append([q for _,_,b in rec for q in b])
                    length=15+len(requests.tokens[i]);lengths.append(length)
                    tensors=[*caches[i].key_cache,*caches[i].value_cache]
                    if len(tensors)!=64 or any(not v.is_cuda or v.shape!=(1,8,length,128) for v in tensors):
                        raise ValueError('lost private, growing GPU KV')
                if len(active)==2 and any(u.data_ptr()==v.data_ptr() for u,v in zip(
                        caches[0].key_cache+caches[0].value_cache,caches[1].key_cache+caches[1].value_cache,strict=True)):
                    raise ValueError('KV aliases across requests')
                steps.append(dict(lanes=idxs,inputs=ids,emitted=predicted,kv=lengths,base=e.base.history.copy(),
                                  sources=e.base.sources.copy(),queues=trace,row=rows.bytes-before,guest=read_bytes()-io))
                if geometry is not None:steps[-1]['attention_lengths']=geometry
                if mc1:
                    from harpq.down_generation import check_lane_calls,FUSED,PACK
                    check_lane_calls(e.down_calls,len(active))
                    steps[-1]['mc1_calls']=e.down_calls.copy()
                if a.delay_second and requests.prompts[1] is None and len(requests.tokens[0])==2:
                    second=receive(sys.stdin,1);requests.admit(second)
                    if sys.stdin.read(1):raise ValueError('trailing prompt data')
                    print(ack(1,second),time.monotonic_ns(),flush=True)
        archives=[save(a.out,'lane'+str(i),logits[i],choices[i]) for i in range(2)]
        write(a.out/'result.json',dict(policy=a.two_ready,gpu=GPU,idle=idle,manifest=MANIFEST,map=MAP,fit=PROBE,
              package=PACKAGE,kernel=sha256_file(a.kernel),leaf=sha256_file(a.leaf_queue),index=INDEX,
              threads=torch.get_num_threads(),shared=shared,pool={k:v.numel() for k,v in e.base.pools.items()},
              tokens=requests.tokens,archives=archives,steps=steps,gpu_cap=cap,torch_peak=torch.cuda.max_memory_reserved(),
              lane_rms=True,norm_probe=norm_probe,**(dict(mc1=dict(pack=PACK,kernel=FUSED)) if mc1 else {}),
              host_peak=int((cg/'memory.peak').read_text()),scope=cg.name))
    finally:rows.close();e.close()
