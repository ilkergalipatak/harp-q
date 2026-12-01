"""Fixed W6 crossed-tape intervention. Model workers only see the 96 route hashes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from .lazy_experts import bound_bytes
from .mistral_cell_cross import decompose, membership

RAW={
    'original':'a5546c0ffb51d98f3e49e7542068cb903e27320d392e0c059656e6690f75af0a',
    'anchor':'05ac0eaf968cf96940ed26d08c20d60f9e18a693f38ae35ff9216877e7e1f764',
    'table':'a4efe8855347be1b18f44c6f859b54852e0c6134a451ee512a6c88b6734dcbaa',
}
ROSTER='2b5f09ca18c75b11939c6fee1362a47e02c4231c9f85bf620fb6a185f0a157e1'
PACK='027d3946e59237ba3958bb802db1732a87032bf02ba786f13a0cf4122e229906'
CELLS=('original-original','anchor-anchor','table-table','table-original',
       'original-table','table-anchor','anchor-table')


def seal(root,out):
    hashes={}
    for arm,pin in RAW.items():
        v=json.loads(bound_bytes(root/arm/'result.json',pin,1<<20))
        ranks=v['batches'][0]['selections']
        hashes[arm]=[ranks[str(i)]['hash'] for i in range(32)]
    raw=json.dumps(hashes,sort_keys=True,separators=(',',':')).encode()
    if sha256(raw).hexdigest()!=ROSTER:raise ValueError('wrong archived W6 route hashes')
    with out.open('xb') as f:f.write(raw)


class RouteTape:
    def __init__(self,root,pins,capture):
        self.root,self.pins,self.capture=root,pins,capture
        self.count=0

    def __call__(self,i,ranks):
        if (i!=self.count or i not in range(32) or ranks.shape!=(64,64,59) or
                ranks.dtype.kind not in 'iu' or ranks.min()<0 or ranks.max()>=448):
            raise ValueError('unexpected W6 route call')
        path=self.root/f'layer-{i}.bin'
        pin=self.pins[i]
        if self.capture:
            raw=ranks.astype('<u2').tobytes()
            if sha256(raw).hexdigest()!=pin:raise ValueError('natural route changed')
            with path.open('xb') as f:f.write(raw)
            picked=None
        else:
            picked=np.frombuffer(bound_bytes(path,pin,64*64*59*2),'<u2').reshape(ranks.shape)
        self.count+=1
        return picked


def effects(*cells):
    vals=[np.asarray(x,'f8') for x in cells]
    if len(vals)!=4 or any(x.shape!=(64,64) or not np.isfinite(x).all() or x.min()<0 for x in vals):
        raise ValueError('expected four complete matched loss panels')
    ix=np.random.Generator(np.random.PCG64(620473)).integers(0,64,(10000,64))
    out={}
    for key,sl in [('prefill',slice(0,16)),('suffix',slice(16,64))]:
        a,b,c,d=[x[:,sl].mean(1) for x in vals]
        out[key]=decompose(a,b,c,d)
        contrast=b-c
        out[key]['weight_minus_route']=dict(mean=float(contrast.mean()),
            ci95=np.quantile(contrast[ix].mean(1),[.025,.975]).tolist())
    return out


def turnover(old,new,bands=448):
    if old.shape!=new.shape:raise ValueError('unpaired route rows')
    left,right=membership(old,bands),membership(new,bands)
    k=old.shape[-1]
    # Cardinality of the intersection is invariant to the ranking order.
    lost=k-(left & right).sum(axis=-1)
    hist=np.bincount(lost.ravel(),minlength=k+1)
    exact=int(np.all(old==new,axis=-1).sum())
    return dict(sites=lost.size,unchanged=exact,order_only=int(hist[0])-exact,
                set_changed=lost.size-int(hist[0]),replaced=int(lost.sum()),hist=hist.tolist())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('parent',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();seal(a.parent,a.out)
