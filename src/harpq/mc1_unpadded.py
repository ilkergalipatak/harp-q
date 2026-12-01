"""Two unpadded Mistral forwards interleaved at mandatory packet acquisition."""
import torch
from transformers.models.mistral import modeling_mistral as mistral


def forward(net,project,states,caches):
    """project(module, lane inputs) acquires exactly once, then computes at the actual widths."""
    if len(states)!=2 or len(caches)!=2 or caches[0] is caches[1] or net.config._attn_implementation!='eager':
        raise ValueError('expected two private eager lanes')
    model=net.model;positions=[];masks=[];ropes=[];evidence=[]
    for x,cache in zip(states,caches,strict=True):
        past=cache.get_seq_length();p=torch.arange(past,past+x.shape[1],device=x.device)
        positions.append(p);masks.append(model._update_causal_mask(None,x,p,cache,False))
        ropes.append(model.rotary_emb(x,p.unsqueeze(0)))
    for i,layer in enumerate(model.layers):
        att=layer.self_attn;mlp=layer.mlp;before=states
        h=[layer.input_layernorm(x) for x in before]
        q,k,v=[project(m,h) for m in (att.q_proj,att.k_proj,att.v_proj)]
        attended=[];observed=[]
        for j,cache in enumerate(caches):
            width=h[j].shape[1];shape=(1,width,-1,att.head_dim)
            query,key,value=[t[j].view(shape).transpose(1,2) for t in (q,k,v)]
            cos,sin=ropes[j];query,key=mistral.apply_rotary_pos_emb(query,key,cos,sin)
            past=cache.get_seq_length(i)
            key,value=cache.update(key,value,i,dict(cos=cos,sin=sin,cache_position=positions[j]))
            z,_=mistral.eager_attention_forward(att,query,key,value,masks[j],dropout=0.,
                      scaling=att.scaling,sliding_window=getattr(att.config,'sliding_window',None))
            attended.append(z.reshape(1,width,-1).contiguous())
            observed.append([query.shape[-2],past,key.shape[-2]])
        evidence.append(observed)
        states=[x+y for x,y in zip(before,project(att.o_proj,attended),strict=True)]
        h=[layer.post_attention_layernorm(x) for x in states]
        gates=[mlp.act_fn(z) for z in project(mlp.gate_proj,h)]
        up=project(mlp.up_proj,h)
        states=[x+y for x,y in zip(states,project(mlp.down_proj,[a*b for a,b in zip(gates,up,strict=True)]),strict=True)]
    return [net.lm_head(model.norm(x))[0] for x in states],evidence
