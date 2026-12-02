"""Independent CPU reduction of per-window unpaid projection errors."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope
from audit_live_funded import check
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.mistral_spec import SHARDS
from harpq.v4_unpaid_subspace import factor_bill,summarize


def audit(path):
    r=json.loads(path.read_text());scope(r);layers=r['details'];energies=[]
    check(r['inputs']==INPUT and r['vbank']==VBANK and r['pins']['base']=='c2f5434d236e93ea52fee75d2e535ac13712f0bb8a0b712426375fcb88bdaea8'
          and r['bf16_shards']=={n:v[1] for n,v in SHARDS.items()} and set(layers)==set(map(str,range(32)))
          and r['bill']==factor_bill() and r['bill']['max_per_stripe']<r['bill']['slack_per_stripe'],'wrong source or bill')
    for i in range(32):
        z=layers[str(i)];p=np.array(z['probe']);e=np.array(z['energy'])
        check(p.shape==(2,2) and np.isfinite(p).all() and np.allclose(*p,rtol=2e-10,atol=2e-10)
              and 0<=z['eigen_relative']<1e-8 and e.shape==(32,4) and np.isfinite(e).all()
              and (e[:,:3]>=0).all() and np.allclose(e[:,1],e[:,0]+e[:,2]-2*e[:,3],rtol=2e-10,atol=1e-10),
              'invalid factors, gates, or SSE identity')
        energies.append(e[:,:2])
    return dict(**summarize(energies),price=factor_bill(),fit_positions=1024,held_positions=1024)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.receipt),sort_keys=True,indent=2,allow_nan=False))
