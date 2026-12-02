"""Geometry and prospective agreement gate for the pinned Mistral GGUF control."""
import numpy as np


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
