"""One actual causal prompt forward. No continuation IDs, union pages or dense weights."""
import time
import numpy as np
import torch
from budget_scope import read_bytes
from harpq.micro_prefill import position_queue
from harpq.qscan import check_queue


def forward(wire,net,e,rows,state,order,cache,*,count=16):
    ids=list(wire.inputs)
    if wire.pos!=0 or count not in (16,64) or len(ids)!=count or not e.micro or e.queue is None or e.base.filled:
        raise ValueError("block needs fresh KV, an empty cache and the registered input length")
    state.names.clear();state.prefix=e.baseplan;e.begin();e.prompt_block=count
    io0=read_bytes();before=rows.bytes;begin=time.monotonic_ns()
    try:
        words=np.frombuffer(b"".join(rows.read(t) for t in ids),dtype="<u2").copy()
        bf16=torch.from_numpy(words).view(torch.bfloat16).cuda()
        y=net(inputs_embeds=bf16.float().reshape(1,count,4096),past_key_values=cache,use_cache=True)
    finally:e.prompt_block=False
    if y.logits.shape!=(1,count,32000):raise ValueError("incomplete prompt logits")
    predictions=y.logits[0].argmax(-1).cpu().tolist()
    for j,(fed,pred) in enumerate(zip(ids,predictions,strict=True)):wire.accept(j,fed,pred)
    wall=time.monotonic_ns()-begin;guest=read_bytes()-io0
    if (y.past_key_values is not cache or state.names!=order or len(order)!=224 or
            [n for n,d,_,_ in e.base.history]!=order or any(d!=e.baseplan[n] for n,d,_,_ in e.base.history)
            or e.base.sources!=["disk"]*224 or e.gate is not None or
            set(e.ranked)!=set(range(32)) or set(e.bills)!=set(e.ranked)):
        raise ValueError("incomplete model or repeated physical acquisition")
    kv=(*cache.key_cache,*cache.value_cache)
    if len(kv)!=64 or any(not z.is_cuda or z.shape!=(1,8,count,128) for z in kv):raise ValueError("prefill KV")
    choices=np.stack([e.ranked[i] for i in range(32)],axis=1)
    pages=np.asarray([e.bills[i] for i in range(32)]).sum(0).tolist()
    if any(check_queue(c,position_queue(e.queue_bills,32,count,j),
            resident_previous=choices[j-1] if j and getattr(e,'selector_slot',False) else None)!=pages[j]
            for j,c in enumerate(choices)):
        raise ValueError("read receipt does not describe this position's requested pages")
    measured=dict(inputs=ids,predictions=predictions,ns=wall,guest_read_bytes=guest,base_history=e.base.history.copy(),
                  sources=e.base.sources.copy(),pages=pages,leaf_queue=e.queue_bills,
                  embedding=[rows.bytes-before,bf16.numel()*bf16.element_size()])
    return measured,y.logits[0].cpu().numpy().copy(),choices
