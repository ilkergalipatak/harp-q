"""Price optional-layer gaps on sealed, already executed Granite extents; no model execution."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from harpq.granite_rtn_placement import expert_transfer
from harpq.integrity import sha256_file


def screen(study,ledger):
    require(sha256_file(ledger)=='63ee850e4f6215a64d449ef79c48b372e388e349f7e852114c76f9aa3e32682a','wrong native study')
    pins={p:h for h,p in (s.split() for s in ledger.read_text().splitlines())}
    saved=2*2*sum((np.subtract(expert_transfer(p,4,0),expert_transfer(p,3,0)) for p in ('input','output')))
    floor=24*saved;budgets={};identities={}
    for cap in ('tight','wide'):
        baseline=[]
        for wave in (0,1):
            name=f'{cap}/w{wave}';d=study/name;r=read(d/'period.json',pins[name+'/period.json'])
            require(r['input_mode']=='prompt-only-native' and r['layout']=='extents' and r['positions']==32
                    and r['swap']==0 and r['rc']==0 and all(sha256_file(d/f)==r[k] for f,k in
                    [('io.txt','io'),('routes.bin','routes')]),'wrong wave or file')
            ident=(r['history_sha'],r['routes'])
            if cap=='tight':identities[wave]=ident
            else:require(identities[wave]==ident,'budgets followed different histories')
            routes=np.fromfile(d/'routes.bin','<i4').reshape(10,32,24,8)
            ordered=np.sort(routes,axis=-1)
            require(ordered.min()>=0 and ordered.max()<32 and (np.diff(ordered,axis=-1)>0).all(),'bad router')
            raw=np.loadtxt(d/'io.txt',dtype=np.int64).reshape(10,32,24,2,8,8)
            for p,part in enumerate(('input','output')):
                a=raw[:,:,:,p];prior=a[...,7];depth=a[...,3]
                require((a[...,0]==np.arange(24)[None,None,:,None]).all() and np.array_equal(a[...,1],ordered)
                        and (a[...,2]==p).all() and np.array_equal(depth,a[...,4]) and np.isin(prior,[0,1,2]).all()
                        and np.array_equal(depth,3+((ordered==routes[...,:1])|(ordered==routes[...,1:2]))),'route or precision mismatch')
                for k in (3,4):
                    for t in (0,1,2):
                        require((a[...,5:7][(depth==k)&(prior==t)]==expert_transfer(part,k,t)).all(),'bill mismatch')
            # Two warm-ups in each wave do not enter the measured panel.
            baseline.extend(raw[2:,17:19,:,:,:,5:7].sum(axis=(1,2,3,4)).tolist())
        v=np.asarray(baseline);require(v.shape==(16,2) and (v>=floor).all(),'incomplete measured requests')
        budgets[cap]=dict(healthy_two_positions_min=v.min(0).tolist(),healthy_two_positions_max=v.max(0).tolist())
    return dict(budgets=budgets,prompts=16,positions=[17,18],layers=[0,23],single_layer_avoided=saved.tolist(),
                full_replay_floor=floor.tolist(),counterfactual=True,quality_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('ledger',type=Path)
    a=p.parse_args();print(json.dumps(screen(a.study,a.ledger),sort_keys=True))
