"""Reduce independently bound vocabulary outputs on WSL; replay the statistics on CPU."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_conditional_up import SEAL
from audit_down_geometry import PRIOR
from audit_ffn_floor import read,load,scope
from audit_live_funded import check
from audit_w2_first import evaluate
from harpq.down_sensitivity import modes,summary,use_alt
from harpq.ffn_floor import NAMES
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.refinement_regret import QUOTA

GEO='down-geometry.json'


def audit(d,oldp,panel,*,create=False,full=False):
    old=read(oldp/'result.json',PRIOR);scope(old);scopes={old['scope']};seal=read(panel/'seal.json',SEAL)
    ids=np.load(BytesIO(bound_bytes(panel/'targets.npy',seal['targets'],65536)),allow_pickle=False)
    check(ids[:,:64].tobytes()==bound_bytes(panel/'inputs.i64',old['inputs'],32768),'wrong labels')
    pins={};cache={};corners={};comp=d/'sensitivity-compact.npz';bind=d/'sensitivity-compact.json'
    if not create:meta=json.loads(bind.read_text());cache=load(comp,meta['compact'],4<<20)
    for side,anchor in [('add','v4-v4'),('remove','v4-tc')]:
        p=d/(side+'-screen');file=p/'result.json';r=json.loads(file.read_text());scope(r)
        check(r['scope'] not in scopes and r['direction']==side and r['rule']=='replace-complete-down-v1'
              and all(r[k]==old[k] for k in ('vbank','alt_bank','book','alt_book','maps','fit','inputs','manifest','reference_bytes'))
              and set(r['pins'])==set(r['routes'])==set(modes()) and r['pins']['base']==old['pins'][anchor],'wrong worker')
        scopes.add(r['scope']);pins[side]=sha256_file(file);corners[side]=evaluate(oldp,anchor,old['pins'][anchor],ids)[0]
        w=load(p/'witness.npz',r['witness'],10<<20)
        for k in modes():
            tr=r['routes'][k];check(set(tr)==set(NAMES) and all(t==('diag' if n.endswith('gate_proj') else list(QUOTA)
                     if n.endswith('up_proj') else 'tc' if use_alt(k,n,side) else 'v4') for n,t in tr.items()),'wrong intervention')
            for i in range(32):
                key=f'L{i:02d}_{k}_'
                check(all(np.array_equal(np.sort(w[key+v]),np.arange(112)) for v in ('ru','rd')),'wrong purchase coverage')
            tag=side+'_'+k
            if create or full:
                loss=evaluate(p,k,r['pins'][k],ids)[0]
                if create:cache[tag]=loss
                else:check(np.array_equal(loss,cache[tag]),'compact does not match raw scores')
            check(cache[tag].shape==(64,64) and cache[tag].dtype=='f8' and np.isfinite(cache[tag]).all() and
                  cache[tag].min()>=0,'invalid NLL')
        check(np.array_equal(cache[side+'_base'],corners[side]),'changed baseline losses')
    if create:
        with comp.open('xb') as f:np.savez_compressed(f,**cache)
        with bind.open('x') as f:json.dump(dict(workers=pins,compact=sha256_file(comp)),f,sort_keys=True)
    else:check(meta['workers']==pins,'unbound compact')
    check(set(cache)=={s+'_'+k for s in ('add','remove') for k in modes()},'wrong compact keys')
    avg=lambda v:v[:,16:].mean(1);fullgap=avg(corners['remove']-corners['add'])
    delta=np.stack([np.stack([sign*avg(cache[s+'_'+k]-corners[s]) for k in modes()[1:]]) for s,sign in [('add',1),('remove',-1)]])
    geo=json.loads((d/GEO).read_text())['carriers'];g=np.array(geo['v4-v4']['ratios_by_layer'])-1
    out=summary(delta,fullgap,g)
    # A remove-one swap starts on the two-state carrier; compare against its local geometry too.
    out['remove']['opposite_to_local_sse']=int(np.sum(delta[1,:32].mean(1)*(np.array(geo['v4-tc']['ratios_by_layer'])-1)<0))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','panel'):p.add_argument(k,type=Path)
    p.add_argument('--create',action='store_true');p.add_argument('--full',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    val=json.dumps(audit(a.root,a.prior,a.panel,create=a.create,full=a.full),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(val+'\n')
    print(val)
