"""Same-weight price/quality experiment, two-prefix research branch only."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np
from anchor_children import select
from price_packet_anchor import decode
from score_packet_quality import H, IDS, NAME, PREP, novel_positions, read, vectors

CAT='266d0afa425c59debc01dd3840ea3927b0cf64c217383b9909aafb0fb739da79'
PANEL='0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78'


def packets(catalog,x,pairs=None):
    """One read per purchased aligned extent; the fit mode prices both options."""
    indices=[];size=(Path('anchor/catalog.json').stat().st_size+4095)//4096*4096
    x=x.astype(np.float64);out=[]
    with ExitStack() as st:
        files=[st.enter_context(Path('anchor',name).open('rb')) for name in ('base.pack','low.pack')]
        for i in range(32):
            sides=[]
            for side in (0,1):
                k=2*i+side; bits=(0,1) if pairs is None else (pairs[i][side],)
                chunks=[]
                for s in range(max(bits)+1):
                    off,n,h=catalog[k][s];files[s].seek(off);buf=files[s].read(n)
                    assert len(buf)==n and sha256(buf).hexdigest()==h
                    size+=n;indices.append((k,s));chunks.append(buf)
                part=x[:,7680:] if side else x[:,:7680]
                sides.append([part@decode(chunks[0],chunks[1] if b else None,k).reshape(128,-1).astype(np.float64).T for b in bits])
            out.append(np.array([[(l+r).astype('<f4') for r in sides[1]] for l in sides[0]]))
    assert len(indices)==len(set(indices)) and len([s for _,s in indices if s==0])==64
    return np.array(out),size,len(indices)


def reference(x,prep):
    ys=[];digest=sha256();x=x.astype(np.float64)
    with Path(os.environ['ORIG']).open('rb') as f:
        n,=struct.unpack('<Q',f.read(8));assert n==23608
        header=json.loads(f.read(n));meta=header[NAME+'.weight']
        assert meta==dict(dtype='BF16',shape=[4096,14336],data_offsets=[3751944192,3869384704])
        f.seek(8+n+meta['data_offsets'][0])
        for i in range(32):
            raw=f.read(128*14336*2);digest.update(raw)
            w=(np.frombuffer(raw,'<u2').astype('<u4')<<16).view('<f4').reshape(128,14336)
            ys.append((x@w.astype(np.float64).T).astype('<f4'))
    assert digest.hexdigest()==prep['bf16_tensor']
    return np.array(ys)


def main(mode):
    pkg=Path(os.environ['PKG']);ctrl=Path(os.environ['CONTROL'])
    assert H(pkg/'prepare.json')==PREP and H(Path('anchor/catalog.json'))==CAT
    prep=read(pkg/'prepare.json');cat=read(Path('anchor/catalog.json'))['rows']
    costs=[(cat[2*i][1][1],cat[2*i+1][1][1]) for i in range(32)]
    base=sum(c[0][1] for c in cat)+12288
    assert base==17276928 and costs==[(249856,217088)]*32
    assert H(ctrl/'projection.jsonl')==prep['reference']
    tr=[json.loads(s) for s in (ctrl/'projection.jsonl').read_text().splitlines()]
    train=vectors(ctrl,tr,'x',14336)
    if mode=='fit':
        ref=reference(train,prep)
        orig=pkg/'oracle.0.f32';assert H(orig)==prep['oracle'][0]
        assert np.allclose(ref.transpose(1,0,2).reshape(24,4096),np.fromfile(orig,'<f4').reshape(24,4096),atol=1e-7,rtol=1e-7)
        all_y,full,requests=packets(cat,train);assert requests==128 and full==32219136
        losses=np.square(all_y.astype(np.float64)-ref[:,None,None]).sum(axis=(3,4))
        s,b,ps=select(losses,costs,base,30<<20)
        return dict(pairs=ps,paid=b,fit_sse=s,source=H(Path(__file__)),allocator=H(Path('anchor_children.py')),catalog=CAT)
    assert mode=='score'
    f=Path('children.json');assert H(f)==os.environ['CHILD_SHA256']
    fit=read(f);assert fit['source']==H(Path(__file__)) and fit['allocator']==H(Path('anchor_children.py')) and fit['catalog']==CAT
    ps=fit['pairs'];panel=Path(os.environ['PANEL']);assert H(panel/'report.json')==PANEL
    assert H(Path(os.environ['I']))==IDS
    ids=np.fromfile(os.environ['I'],'<i8').reshape(64,64)[:,:24]
    records=[]
    for r in read(panel/'report.json')['records']:
        row=r['row'];d=panel/f'row.{row}';assert H(d/'panel.json')==r['panel']
        steps=read(d/'panel.json')['steps']
        x=vectors(d,steps,'x',14336);old=vectors(d,steps,'y',4096)
        valid=novel_positions(ids[4],train,ids[row],x);assert valid==r['valid']
        ref=reference(x,prep);gold=ref[:,valid].astype(np.float64);den=float(np.square(gold).sum())
        assert np.isclose(den,r['denom'],rtol=1e-12)
        errors={};prices={};counts={}
        for arm,choice in (('frozen',ps),('rotated',ps[-1:]+ps[:-1]),('full',[(1,1)]*32)):
            data,bill,calls=packets(cat,x,choice);y=data[:,0,0]
            assert bill==(32219136 if arm=='full' else fit['paid']) and bill<=(45 if arm=='full' else 30)<<20
            if arm=='full':
                assert np.allclose(y.transpose(1,0,2).reshape(24,4096),old,rtol=2e-4,atol=2e-4)
            errors[arm]=float(np.square(y[:,valid].astype(np.float64)-gold).sum())
            prices[arm]=bill;counts[arm]=calls
        records.append(dict(row=row,n=len(valid),den=den,sse=errors,price=prices,requests=counts,
                            q4=r['q4'],static=r['cases'][0]['static']))
    den=sum(r['den'] for r in records)
    pooled={k:(sum(r['sse'][k] for r in records)/den)**.5 for k in ('frozen','rotated','full')}
    pooled.update({k:(sum(r[k] for r in records)/den)**.5 for k in ('q4','static')})
    return dict(plan=H(f),records=records,pooled=pooled,advance=pooled['frozen']<=1.10*pooled['q4'] and
                all(r['sse']['frozen']<min(r['static'],r['sse']['rotated']) for r in records))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(main(sys.argv[1]),sort_keys=True,allow_nan=False))
