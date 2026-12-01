"""Secondary tokenwise check for cancellation in the matched short/long shape bridge."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np
from audit_mc1_deployment32 import index,panel_inputs,read,require
from audit_mc1_long_positions import job
from audit_mc1_quarter import archive
from audit_mc1_static_external import PRIOR_SCORES
from audit_micro_teacher import ledger
from harpq.lazy_experts import bound_bytes
from harpq.mc1_deployment32 import ROWS
from harpq.mc1_long_positions import shape_errors
from harpq.mistral_quality import token_losses
from score_mc1_deployment32 import external

PHYSICAL='96cd125b1e96d2b40e21b077e81956078ce017b252f19c9309096ea61acccb64'


def profile(work,long,previous,confirm,longpin):
    p=read(work/'verified.json',PHYSICAL)
    c=read(long/'verified.json',longpin);require(c['physical']==PHYSICAL)
    phys=index(work/'panel.sha256',p['physical_ledger'])
    inputs=panel_inputs(confirm);shortq=external(work/'q4',inputs,p['q4_source'],p['scorer'])
    old=ledger(previous/'scores.sha256',PRIOR_SCORES);new=ledger(long/'workers.sha256',c['workers'])
    q=json.loads(bound_bytes(long/'q4-losses.json',c['q4'],2<<20))
    out={}
    for k in ('wiki','play'):
        dense=np.vstack([job(long,previous,k,j,old,new[f'{k}-{j}-targets/result.json'])[0] for j in range(8)])
        short=[];ref=[]
        for i in ROWS:
            tag=f'g2-d{i:03}-{k}';name=f'{tag}/result.json';r=read(work/name,phys[name])
            x,_=archive(work/tag/'own.npz',r['panels']['own']['archive'],16)
            h16=token_losses(x[None],inputs[k][i:i+1,1:17])[0];q16=shortq[k,i][0]
            np.testing.assert_allclose(h16-q16,p['periods'][tag]['position_deltas'],rtol=0,atol=1e-12)
            short.append(h16);ref.append(q16)
        out[k]={arm:shape_errors(rows,tape[list(ROWS),:16]) for arm,rows,tape in
                [('harp',short,dense),('q4',ref,np.asarray(q[k]))]}
        b=c['sources'][k]['bridge']
        require(abs(out[k]['harp']['signed_mean']-b['harp_shape'])<1e-12 and
                abs(out[k]['q4']['signed_mean']+b['q4_shape'])<1e-12)
    return dict(physical=PHYSICAL,long=longpin,sources=out)


if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    for k in ('work','long','previous','confirm','longpin'):
        ap.add_argument(k,type=str if k=='longpin' else Path)
    print(json.dumps(profile(**vars(ap.parse_args())),sort_keys=True,allow_nan=False))
