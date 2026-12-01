"""One trained layer at a time, without replacing the deployed 16+48 arithmetic shapes."""
import numpy as np
import torch

from budget_scope import read_bytes
from harpq.layer_replay import chunks,verify_visits


def forward(wire,net,e,rows,state,order,cache):
    ids=list(wire.history)
    if wire.pos!=0 or len(ids)!=64 or not e.micro or not e.queue or e.base.filled:
        raise ValueError('replay requires a cold unaided 64-position teacher')
    model=net.model;layers=model.layers;norm=model.norm;args=[];hidden=[]
    visits=[];queue=[];choices=[];paid=np.zeros((64,3),dtype='i8')
    lengths=[];embedding=[0,0];begin=read_bytes();state.prefix=e.baseplan
    def capture(_mod,pos,kw):
        if len(pos)!=1 or kw.get('past_key_value') is not cache or not kw.get('use_cache'):
            raise ValueError('unknown decoder layer interface')
        args.append(kw.copy())
    hook=layers[0].register_forward_pre_hook(capture,with_kwargs=True)
    try:
        # Use the real input/rotary/mask preparation on its original growing cache.
        model.layers=torch.nn.ModuleList([layers[0]]);model.norm=torch.nn.Identity()
        for i,layer in enumerate(layers):
            if i==1:hook.remove()
            names=order[7*i:7*i+7];layer_visits=[];ranks=[];seq=[]
            e.base.release_host();e.base.filled.clear();e.base.reader.receipts.clear()
            e.base.slots=e.layer_slots[i]
            for j,(start,count) in enumerate(chunks()):
                e.begin();state.names.clear();e.prompt_block=16 if not j else False
                if not i:
                    before=rows.bytes
                    buf=b''.join(rows.read(t) for t in ids[start:start+count])
                    word=torch.from_numpy(np.frombuffer(buf,dtype='<u2').copy()).view(torch.bfloat16).cuda()
                    embedding[0]+=rows.bytes-before;embedding[1]+=word.nbytes
                    x=word.float().reshape(1,count,4096)
                    h=model(inputs_embeds=x,past_key_values=cache,use_cache=True).last_hidden_state
                else:
                    h=layer(hidden[j],**args[j])[0]
                kv=cache.key_cache[i],cache.value_cache[i]
                if (any(not t.is_cuda or t.shape!=(1,8,start+count,128) for t in kv)
                        or h.shape!=(1,count,4096) or not h.is_cuda or state.names!=names
                        or set(e.ranked)!={i} or set(e.bills)!={i} or e.gate is not None
                        or len(e.queue_bills)!=count):
                    raise ValueError('wrong shape, layer, live KV, or missing selection')
                layer_visits.append([[list(r) for r in e.base.history],e.base.sources.copy()])
                ranks.extend(e.ranked[i].reshape(count,472))
                paid[start:start+count]+=np.asarray(e.bills[i]).reshape(count,3)
                queue.extend(e.queue_bills);seq.append(h)
            verify_visits(layer_visits,layer_visits[0][0])
            if len(args)!=49 or set(e.base.filled)!=set(names):raise ValueError('incomplete layer state')
            visits.append(layer_visits);choices.append(np.stack(ranks));hidden=seq
            lengths.append([int(t.shape[2]) for t in (cache.key_cache[i],cache.value_cache[i])])
        logits=np.concatenate([net.lm_head(norm(t)[:,:,:])[0].cpu().numpy() for t in hidden])
    finally:
        hook.remove();model.layers=layers;model.norm=norm;e.prompt_block=False
    predictions=logits.argmax(1).tolist()
    for p,(token,choice) in enumerate(zip(ids,predictions,strict=True)):wire.accept(p,token,choice)
    return dict(inputs=ids,predictions=predictions,visits=visits,kv=lengths,embedding=embedding,
                pages=paid.tolist(),leaf_queue=queue,guest_read_bytes=read_bytes()-begin),logits,np.stack(choices,axis=1)
