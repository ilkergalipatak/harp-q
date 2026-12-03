"""Offline reference projection vectors. Real GPU consumers never read these arrays."""
import json
import os
from pathlib import Path
import numpy as np
from score_anchor_children import CAT,PANEL,H,read,packets,vectors


def main():
    out=Path.cwd()/'expected';out.mkdir(mode=0o700)
    src=Path(os.environ['ANCHOR']);panel=Path(os.environ['PANEL'])
    os.chdir(src)
    assert H(Path('anchor/catalog.json'))==CAT and H(panel/'report.json')==PANEL
    assert H(Path('children.json'))=='ac1e28cd2550c2cc656e1da7e7e50afca970fbbae1b02d8d79170c9860b208c6'
    cat=read(Path('anchor/catalog.json'))['rows'];ps=read(Path('children.json'))['pairs']
    meta={}
    for rec in read(panel/'report.json')['records']:
        row=rec['row'];d=panel/f'row.{row}';assert H(d/'panel.json')==rec['panel']
        steps=read(d/'panel.json')['steps'];x=vectors(d,steps,'x',14336);old=vectors(d,steps,'y',4096)
        for key,p in (('partial',ps),('full',[(1,1)]*32)):
            a,_,_=packets(cat,x,p);vals=a[:,0,0].transpose(1,0,2).reshape(24,4096).copy()
            assert np.isfinite(vals).all()
            if key=='full':assert np.allclose(vals,old,rtol=2e-4,atol=2e-4)
            f=out/f'{row}.{key}.f32'
            with f.open('xb') as stream:stream.write(vals.tobytes())
            meta[f.name]=H(f)
    with (out/'index.json').open('x') as stream:json.dump(meta,stream,sort_keys=True)


if __name__=='__main__':main()
