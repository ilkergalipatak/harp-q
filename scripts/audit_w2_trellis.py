"""Compare each physical tile with its previously recorded, independent V4 control."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_ffn_floor import scope,read
from audit_live_funded import check
from audit_w4_activation import SIDE
from harpq.learned_bands import MAPS
from harpq.mistral_spec import SHARDS
from harpq.v4_prefix import BOOK,tile_coords
from harpq.w2_trellis import funded_screen

OLD='11fdf1a1d6b484a1dbf0debb08c17ce1b2d57e04c9f9f556665ad9536baf1a16'


def audit(p,prior):
    r=json.loads(p.read_text());old=read(prior,OLD);scope(r);scope(old)
    names={f'model.layers.{i}.mlp.{role}_proj' for i in range(32) for role in ('up','down')}
    check((r['codec'],r['book'],r['maps'],r['side'],r['shards'])==
          ('two-state-w2-v1',BOOK,MAPS,SIDE,{k:h for k,(_,h) in SHARDS.items()}) and r['scope']!=old['scope']
          and set(r['records'])==names==set(old['records']),'wrong sources')
    out={};drift=0.
    for role,rows,cols,prefix in [('up',14336,4096,2),('down',4096,14336,4)]:
        totals=np.zeros((2,prefix));wins=0;layers=[]
        for i in range(32):
            n=f'model.layers.{i}.mlp.{role}_proj';s=np.zeros_like(totals)
            for a,b,xy in zip(r['records'][n],old['records'][n],tile_coords(i,rows//128,cols//128),strict=True):
                stock=np.array(a['stock']);candidate=np.array(a['trellis']);prev=np.array(b['new'])
                check(a['tile']==b['tile']==list(xy) and a['bytes']==[4608]+[4352]*(prefix-1) and stock.shape==candidate.shape==(prefix,)
                      and np.all(stock>0) and np.all(candidate>0) and np.isfinite(candidate).all()
                      and np.allclose(stock,prev,rtol=2e-6,atol=0),'different paired tile or frozen baseline')
                drift=max(drift,float(np.max(abs(stock-prev)/prev)));s+=[stock,candidate]
            totals+=s;wins+=int(s[1,0]<s[0,0]);layers.append(float(s[1,0]/s[0,0]))
        out[role]=dict(ratios=(totals[1]/totals[0]).tolist(),wins=wins,w2_layer_ratio=layers)
    return dict(roles=out,passes=funded_screen(out),tiles=512,weights=8388608,max_baseline_relative_drift=drift)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('result',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();result=json.dumps(audit(a.result,a.prior),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(result+'\n')
    print(result)
