"""Offline byte/FP32 witnesses for conventional K-quant anchors. No GPU or network."""
import argparse,ctypes as ct,json,re
from hashlib import sha256
from pathlib import Path
import numpy as np
from harpq.k_anchor import split,join,put,WIDTH
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from score_llama_control import GGUF

ROLES={'attn_q':'self_attn.q_proj','attn_k':'self_attn.k_proj','attn_v':'self_attn.v_proj',
       'attn_output':'self_attn.o_proj','ffn_up':'mlp.up_proj','ffn_gate':'mlp.gate_proj','ffn_down':'mlp.down_proj'}


def prepare(a):
    import gguf
    if sha256_file(a.source)!=GGUF:raise ValueError('wrong GGUF')
    a.out.mkdir(mode=0o700)
    crc=native_checksum(a.crc);c=ct.CDLL(str(a.ggml.resolve()))
    index={};norms={};coeffs=0
    for tensor in gguf.GGUFReader(a.source).tensors:
        name=tensor.name;kind=tensor.tensor_type.name
        if kind=='F32':
            if not re.fullmatch(r'(output_norm|blk\.\d+\.(attn_norm|ffn_norm))\.weight',name):
                raise ValueError('unexpected F32 tensor')
            v=tensor.data.tobytes()
            if len(v)!=4096*4:raise ValueError('norm shape')
            with (a.out/name).open('xb') as f:f.write(v)
            norms[name]=sha256(v).hexdigest();continue
        if kind not in WIDTH or name in index:raise ValueError('unexpected K tensor')
        cols,rows=map(int,tensor.shape)
        raw=tensor.data.reshape(-1,sum(WIDTH[kind]))
        parts=split(kind,raw)
        if not np.array_equal(join(kind,parts),raw):raise ValueError('full code bytes changed')
        m=put(a.out,name,kind,rows,cols,parts,crc);del parts
        m['source_blocks']=sha256(raw).hexdigest()
        # Independent reference: mask original GGML bytes directly, then call the C decoder.
        decode=getattr(c,'dequantize_row_'+kind.lower()[:-1]+'K')
        decode.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_int64];decode.restype=None
        hashes=[sha256() for _ in WIDTH[kind]]
        for j in range(0,len(raw),128*cols//256):
            orig=raw[j:j+128*cols//256]
            for d,h in enumerate(hashes,1):
                buf=orig.copy()
                q=buf[:,16:] if kind=='Q4_K' else buf[:,:128]
                missing=len(hashes)-d
                if missing==1:q[:]=(q&0xcc)|0x22
                if missing==2:q[:]=0x88
                y=np.empty((len(buf),256),'f4')
                decode(buf.ctypes.data,y.ctypes.data,y.size)
                if not np.isfinite(y).all():raise ValueError('bad GGML dequantization')
                if j==0:
                    other=gguf.dequantize(buf,tensor.tensor_type).reshape(y.shape)
                    if not np.array_equal(y,other) or not np.any(y):raise ValueError('C/Python reference mismatch')
                y[y==0]=0;h.update(y)
        m['float32']=[h.hexdigest() for h in hashes];index[name]=m
        if name.startswith('blk.'):coeffs+=rows*cols
        if len(index)%28==0:print('matrices',len(index),flush=True)
    expected={f'blk.{b}.{role}.weight' for b in range(32) for role in ROLES}
    if (set(index)!=expected|{'output.weight','token_embd.weight'} or coeffs!=6979321856 or
        set(norms)!={'output_norm.weight'}|{f'blk.{b}.{r}_norm.weight' for b in range(32) for r in ('attn','ffn')}):
        raise ValueError('incomplete Mistral')
    with (a.out/'manifest.json').open('x') as f:
        json.dump(dict(format='HQKA0001',source=GGUF,ggml=sha256_file(a.ggml),index=index,norms=norms),
                  f,sort_keys=True,allow_nan=False)
    print('sealed',sha256_file(a.out/'manifest.json'),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','ggml','crc','out'):p.add_argument(k,type=Path)
    prepare(p.parse_args())
