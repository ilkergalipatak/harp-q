"""Offline compilation only. The deployed scope does not compile this kernel."""
from hashlib import sha256
import json
import os
from pathlib import Path
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource,compile
import triton
from anchor_midpoint_kernel import emit
from sealed_first import check_abi


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    raw=(Path(os.environ['ANCHOR'])/'children.json').read_bytes()
    assert sha256(raw).hexdigest()=='ac1e28cd2550c2cc656e1da7e7e50afca970fbbae1b02d8d79170c9860b208c6'
    assert [k for k,v in enumerate(sum(json.loads(raw)['pairs'],[])) if not v]==[5,9,13,39]
    assert triton.__version__=='3.3.1'
    kernel=compile(ASTSource(emit,{'src':'*u8','dst':'*fp32','B':'constexpr'},{'B':1024}),GPUTarget('cuda',89,32),
                   options=dict(num_warps=4,num_ctas=1,enable_fp_fusion=False))
    assert kernel.metadata.num_warps==4 and kernel.metadata.shared==kernel.metadata.global_scratch_size==0
    assert kernel.metadata.name=='emit'
    check_abi(kernel.asm['ptx'],kernel.metadata.num_warps,kernel.metadata.shared)
    with open('mid.cubin','xb') as f:f.write(kernel.asm['cubin'])
