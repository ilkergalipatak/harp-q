"""Build an sm89 cubin offline from the same verified Triton source, never a model run."""
from hashlib import sha256
import json
import os
from pathlib import Path
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource,compile
import triton
import thin_k_expand
from sealed_first import check_abi

def H(p):return sha256(p.read_bytes()).hexdigest()


def main():
    assert triton.__version__=='3.3.1' and H(Path(thin_k_expand.__file__))=='31327de675365f0625f9778e6c0e9a29c8013fbc1ca37bfef43aa6860e7148ec'
    key='blk.16.ffn_down.weight'
    idx=Path(os.environ['TWIN'])/'common.json'
    seals=Path(os.environ['DTH'])/'common-seals.json'
    oracle=Path(os.environ['RT'])/'quality/result.json'
    assert H(idx)=='f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303'
    assert H(seals)=='d571e9fc92d2d31b29cd7d259bddd4c3db41eb3acd3955e69f2203cfedc7d1ca'
    assert H(oracle)=='77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640'
    meta=json.loads(idx.read_bytes()); source=json.loads(seals.read_bytes())[key]
    assert meta['size']==2253774848 and meta['rows'][key]==[699392000,'|u1',[4096,8064],'Q4_K',[4096,14336]]
    ref=json.loads(oracle.read_bytes())['tensors']['model.layers.16.mlp.down_proj']
    assert ref==[key,'Q4_K',58720256,'60d2ba4b398688ac70a78f9cb15279b12e6a09abfc0b10682a991713e646dfc1']
    assert source=='9e995abf8add044eca5979dbdb9cc6896cec4365c0bede4ec80e978618eacec9'
    constants=dict(COLS=14336,SIX=False,ROTARY=False,B=1024)
    sig={'src':'*u8','dst':'*fp32',**{k:'constexpr' for k in constants}}
    kernel=compile(ASTSource(thin_k_expand.emit,sig,constants),GPUTarget('cuda',89,32),
                   options=dict(num_warps=4,num_ctas=1,enable_fp_fusion=False))
    check_abi(kernel.asm['ptx'],kernel.metadata.num_warps,kernel.metadata.shared)
    image=kernel.asm['cubin']
    assert 0<len(image)<1<<20 and kernel.metadata.num_ctas==1 and kernel.metadata.global_scratch_size==0
    with open('emit.cubin','xb') as f:f.write(image)
    with open('prepare.json','x') as f:json.dump(dict(input=source,output=ref[-1],
        cubin=sha256(image).hexdigest(),ptx=sha256(kernel.asm['ptx'].encode()).hexdigest(),
        source=H(Path(thin_k_expand.__file__)),basis=[H(idx),H(seals),H(oracle)]),f,sort_keys=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    main()
