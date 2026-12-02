"""Geometry and prospective agreement gate for the pinned Mistral GGUF control."""
from hashlib import sha256
from itertools import product
import json
import numpy as np

ARMS=tuple(product((0,1),repeat=3))  # 0 = decoded conventional GGUF; 1 = incumbent.


def inventory_digest(tensors):
    return sha256(json.dumps(tensors,sort_keys=True,separators=(',',':')).encode('ascii')).hexdigest()


def conventional_ffn(name,arm):
    if len(arm)!=3 or any(v not in '01' for v in arm):raise ValueError('bad arm')
    if '.self_attn.' in name:return False
    return arm[('gate_proj','up_proj','down_proj').index(name.rsplit('.',1)[1])]=='0'


def breakdown(losses):
    """Three-factor exact Shapley on paired per-history NLL, not on perplexity."""
    if set(losses)!=set(ARMS) or any(np.shape(a)!=(64,64) or not np.isfinite(a).all() for a in losses.values()):
        raise ValueError('incomplete factorial panel')
    rows={a:v[:,16:].mean(1) for a,v in losses.items()}
    rng=np.random.default_rng(620476);draws=rng.integers(0,64,(10000,64))
    out={};total=np.zeros(64)
    for j,role in enumerate(('aux','attention','ffn')):
        share=np.zeros(64);margins=[]
        for a in ARMS:
            if a[j]:continue
            b=list(a);b[j]=1
            effect=rows[tuple(b)]-rows[a];margins.append(float(effect.mean()))
            w=(1/3,1/6,1/3)[sum(a)]; share+=w*effect
        total+=share
        out[role]=dict(shapley_nats=float(share.mean()),at_q_nats=margins[0],at_h_nats=margins[-1],
                       margins=margins,ci95_nats=np.quantile(share[draws].mean(1),[.025,.975]).tolist())
    if not np.allclose(total,rows[(1,1,1)]-rows[(0,0,0)],atol=1e-12,rtol=0):
        raise ValueError('attribution does not close')
    return out


def layout():
    spec = {
        'lm_head.weight': ('output.weight', (32000,4096), 0),
        'model.norm.weight': ('output_norm.weight', (4096,), 0),
        'model.embed_tokens.weight': ('token_embd.weight', (32000,4096), 0),
    }
    roles = (
        ('self_attn.q_proj','attn_q',(4096,4096),32),
        ('self_attn.k_proj','attn_k',(1024,4096),8),
        ('self_attn.v_proj','attn_v',(1024,4096),0),
        ('self_attn.o_proj','attn_output',(4096,4096),0),
        ('mlp.gate_proj','ffn_gate',(14336,4096),0),
        ('mlp.up_proj','ffn_up',(14336,4096),0),
        ('mlp.down_proj','ffn_down',(4096,14336),0),
        ('input_layernorm.weight','attn_norm',(4096,),0),
        ('post_attention_layernorm.weight','ffn_norm',(4096,),0),
    )
    for i in range(32):
        for hf,wire,shape,heads in roles:
            spec[f'model.layers.{i}.{hf}']=(f'blk.{i}.{wire}.weight',shape,heads)
    return spec


def hf_row_order(rows, heads):
    if heads not in (8,32) or rows!=heads*128:
        raise ValueError('unexpected rotary head geometry')
    return np.arange(rows).reshape(heads,64,2).transpose(0,2,1).ravel()


def agreement(loss, ref, top, ref_top):
    if any(x.shape!=(64,64) for x in (loss,ref,top,ref_top)):
        raise ValueError('incomplete panel')
    if not all(np.isfinite(x).all() and (x>=0).all() for x in (loss,ref)):
        raise ValueError('invalid NLL')
    if any(x.dtype!=np.uint16 or x.max()>=32000 for x in (top,ref_top)):
        raise ValueError('invalid vocabulary ID')
    delta=(loss-ref)[:,16:]
    rel=float(100*np.expm1(delta.mean()))
    mae=float(abs(delta).mean()); p95=float(np.quantile(abs(delta),.95))
    matches=int((top[:,16:]==ref_top[:,16:]).sum())
    # Reference qualification, not a model-quality promotion criterion.
    return {'relative_ppl_pct':rel,'mae_nats':mae,'p95_abs_nats':p95,
            'max_abs_nats':float(abs(delta).max()),'matches':matches,'targets':delta.size,
            'pass':abs(rel)<=.25 and mae<=.04 and p95<=.12 and matches/delta.size>=.98}
