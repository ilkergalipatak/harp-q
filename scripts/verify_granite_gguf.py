"""Rebuild publisher hashes from the exported GGUF, without mounting the source weights."""
import argparse
from hashlib import sha256
from pathlib import Path
import numpy as np
import gguf
from audit_granite_control import read,require
from harpq.granite_gguf import inverse_rope,bf16_bits
from harpq.granite_progressive import BF16_INDEX
from harpq.integrity import sha256_file
from prepare_marian_bands import save

GGUF="6161d36de6fb27504ef37ddabfabe246719082df8cdbb35137b71d11c1458d04"


def run(a):
    inv=read(a.index,BF16_INDEX)["tensors"];require(sha256_file(a.gguf)==GGUF,"wrong GGUF")
    r=gguf.GGUFReader(str(a.gguf));tensors={t.name:t for t in r.tensors};seen=set();sources=set()
    require(len(r.tensors)==len(tensors)==242 and r.fields["general.architecture"].contents()=="granitemoe","inventory")
    fields={"block_count":24,"context_length":131072,"embedding_length":1024,"feed_forward_length":512,
            "expert_count":32,"expert_used_count":8,"vocab_size":49152,"rope.dimension_count":64,
            "attention.head_count":16,"attention.head_count_kv":8,"rope.freq_base":1500000.,
            "attention.layer_norm_rms_epsilon":1e-6,"attention.scale":.015625,"embedding_scale":12.,"residual_scale":.22,"logit_scale":6.}
    require(all(r.fields["granitemoe."+k].contents()==float(np.float32(v)) for k,v in fields.items()),"model metadata")
    def get(k):
        name=k+".weight";t=tensors[name];require(name not in seen,"duplicate map");seen.add(name)
        v=bf16_bits(t.data,t.tensor_type.name)
        require(tuple(v.shape)==tuple(reversed(t.shape)),"GGUF dimension reversal")
        return v
    def check(key,shape,pieces):
        k=key+".weight";require(k not in sources and list(shape)==inv[k][2],"shape mismatch: "+k);sources.add(k)
        for piece,pin in zip(pieces,inv[k][3],strict=True):
            require(sha256(np.ascontiguousarray(piece)).hexdigest()==pin,"publisher hash mismatch: "+k)
    def one(src,gg,heads=None):
        v=get(gg);check(src,v.shape,[v if heads is None else inverse_rope(v,heads)])
    one("model.embed_tokens","token_embd");one("model.norm","output_norm")
    for l in range(24):
        src=f"model.layers.{l}.";gg=f"blk.{l}."
        for k,n,h in (("input_layernorm","attn_norm",None),("post_attention_layernorm","ffn_norm",None),
                ("self_attn.q_proj","attn_q",16),("self_attn.k_proj","attn_k",8),("self_attn.v_proj","attn_v",None),
                ("self_attn.o_proj","attn_output",None),("block_sparse_moe.router.layer","ffn_gate_inp",None)):
            one(src+k,gg+n,h)
        g,u,d=[get(gg+n) for n in ("ffn_gate_exps","ffn_up_exps","ffn_down_exps")]
        require(g.shape==u.shape==(32,512,1024),"merged input inventory")
        check(src+"block_sparse_moe.input_linear",(32,1024,1024),(np.concatenate((v,w),axis=0) for v,w in zip(g,u,strict=True)))
        check(src+"block_sparse_moe.output_linear",d.shape,d)
    n=sum(int(np.prod(z[2])) for z in inv.values())
    require(set(tensors)==seen and set(inv)==sources and n==1334625280,"unaccounted weights")
    save(a.out,dict(gguf=GGUF,index=BF16_INDEX,fields=fields,gguf_tensors=len(seen),original_tensors=len(sources),
                    weights=n,digests=sum(len(z[3]) for z in inv.values()),tied_head=True))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("gguf","index","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
