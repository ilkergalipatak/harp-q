"""Outside both scoring scopes: verify disjoint texts, export fit histories without successors."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from audit_conditional_up import SEAL
from audit_ffn_floor import read
from audit_w4_activation import array
from harpq.block_codec_fit import INPUT
from harpq.w4_activation import FIT,distinct_windows


def histories(fit,panel):
    x=array(fit,FIT);z=read(panel/'seal.json',SEAL);a=array(panel/'targets.npy',z['targets'])
    distinct_windows(x,a);wire=x[:,:64].astype('<i8').tobytes()
    if x.shape!=(32,65) or sha256(wire).hexdigest()!=INPUT:raise ValueError('bad training histories')
    return wire


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('fit','panel','out'):p.add_argument(k,type=Path)
    a=p.parse_args();v=histories(a.fit,a.panel)
    with a.out.open('xb') as f:f.write(v)
