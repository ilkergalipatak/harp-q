"""Factorial effects on A. Both corner systems must replay their independent logits."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_ffn_floor import scope,read,load
from audit_live_funded import check
from audit_trellis_cal import CONTROL,ORIG,audit as verify_cal
from audit_w2_first import evaluate
from harpq.conditional_up import VBANK
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.refinement_regret import QUOTA,decision
from harpq.v4_prefix import BOOK
from harpq.w2_trellis import ROLES


def audit(d,panel):
    cal=verify_cal(d,panel);check(not cal['internal'],'post-failure test out of order')
    old=read(d/'regret-screen/result.json',ORIG);tc=json.loads((d/'trellis-screen/result.json').read_text())
    p=d/'roles-screen';r=json.loads((p/'result.json').read_text());scope(r)
    check(len({r['scope'],old['scope'],tc['scope']})==3 and r['vbank']==VBANK and r['book']==BOOK and
          (r['alt_bank'],r['alt_book'])==(tc['vbank'],tc['book']) and set(r['pins'])==set(r['routes'])==set(ROLES) and
          all(r[k]==tc[k] for k in ('inputs','fit','manifest','reference_bytes','position','maps')) and
          r['pins']['v4-v4']==old['pins'][CONTROL] and r['pins']['tc-tc']==tc['pins'][CONTROL],'endpoint reproduction')
    w=load(p/'witness.npz',r['witness'],8<<20);seal=read(panel/'seal.json',SEAL)
    ids=np.load(BytesIO(bound_bytes(panel/'targets.npy',seal['targets'],65536)),allow_pickle=False)
    v={}
    for k in ROLES:
        check(set(r['routes'][k])==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(QUOTA)
              if n.endswith('up_proj') else 'split-'+k) for n,t in r['routes'][k].items()),'changed routing policy')
        for i in range(32):
            pre=f'L{i:02d}_{k}_'
            check(all(a.dtype=='u1' and np.array_equal(np.sort(a),np.arange(112)) for a in
                      (w[pre+'ru'],w[pre+'rd'])),'invalid groups')
        v[k]=evaluate(p,k,r['pins'][k],ids)[0]
    m={k:float(x[:,16:].mean()) for k,x in v.items()};ds={k:contrast(x,v['v4-v4']) for k,x in v.items()}
    return dict(ppl={k:float(np.exp(x)) for k,x in m.items()},vs_v4=ds,targets=3072,
                eligible_roles=[k for k in ('tc-v4','v4-tc') if decision(ds[k])],
                interaction_nll=m['tc-tc']-m['tc-v4']-m['v4-tc']+m['v4-v4'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('panel',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();raw=json.dumps(audit(a.root,a.panel),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
