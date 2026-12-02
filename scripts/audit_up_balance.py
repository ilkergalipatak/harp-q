"""Model-free reduction over the two disjoint real weight-stripe panels."""
import argparse,json,re
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.up_balance import STRIPES,reduce_screen


def audit(folder):
    r=json.loads((folder/'result.json').read_text());scope(r)
    if (r['inputs']!=INPUT or r['vbank']!=VBANK or r['rule']!='balance-fit' or r['bf16_shards']!={n:v[1] for n,v in SHARDS.items()}
            or r['pins']!={'base':'c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'}
            or set(r['details'])!=set(map(str,range(32)))):raise ValueError('stock fit panel not reproduced')
    grid=[];hist=[]
    for i in range(32):
        z=r['details'][str(i)];counts=np.asarray(z['counts'])
        if (z['stripes']!=[list(v) for v in STRIPES] or counts.shape!=(5,) or counts.dtype.kind not in 'ui'
                or counts.min()<0 or counts.sum()!=4096 or
                not all(re.fullmatch('[0-9a-f]{64}',z[n]) for n in ('map_sha','frames_sha'))):raise ValueError('wrong stripe receipt')
        grid.append(z['energy']);hist.append(counts)
    tally=np.sum(hist,axis=0)
    return dict(**reduce_screen(grid),identity_prefixes=32*12*2,compensated_stripes=32*12,
                sampled_weights=32*12*128*4096,exponents=tally.tolist(),held_histories=16,
                embedded_map_B=1536,parent_pages=37,child_pages=35,receipt=sha256_file(folder/'result.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();v=audit(a.folder)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
