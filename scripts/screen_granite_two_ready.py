"""Trace-only duplicate expert reads for adjacent ready requests, no new routing."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_cert_clock import sealed,witness
from audit_granite_pair import read,require
from harpq.granite_cert_clock import PANEL
from harpq.granite_extent import span
from harpq.granite_two_ready import duplicate_bytes
from harpq.integrity import sha256_file

QUAL='0556d799177e904b00e31675e76dfd02422b50ac4209bafc0397c8ddee1eadee'


def report(d):
    q=read(d/'qualification.json',QUAL);pins=sealed(d,False,q['ledger'])
    require(q['passed'] and q['panel']==PANEL and sha256_file(d/'panel.json')==PANEL,'wrong study')
    base=[sum(span(p,0,3)[j] for p in ('input','output')) for j in (1,2)]
    refine=[sum(span(p,1,4)[j] for p in ('input','output')) for j in (1,2)]
    cells={}
    for b in ('tight','wide'):
        pairs=[]
        for wave in (0,1):
            tag=f'{b}/qB-{wave}';path=d/tag;row=q['workers'][tag]
            r=read(path/'period.json',pins[tag+'/period.json'])
            require(row['period']==pins[tag+'/period.json'] and sha256_file(path/'io.txt')==r['io'] and
                    sha256_file(path/'routes.bin')==r['routes'],'wrong physical trace')
            raw=np.loadtxt(path/'io.txt',dtype='i8').reshape(10,32,24,8,2,8)
            ids=np.fromfile(path/'routes.bin',dtype='<i4').reshape(10,32,24,8)
            require(witness(raw,range(10))==row['trace'] and witness(ids,range(10))==row['numerical'][1],
                    'mismatched original request order')
            local=[]
            for j in (2,4,6,8):
                t=raw[j:j+2,16:];route=ids[j:j+2,16:];tiers=t[...,0,7]
                require(np.array_equal(tiers,t[...,1,7]) and
                        np.all(t[...,1]==np.sort(route,axis=-1)[...,None]),'different experts or tiers')
                v=duplicate_bytes(route,tiers,base,refine)
                require(v['serial']==t[...,5:7].reshape(-1,2).sum(0).tolist(),'different byte geometry')
                local.append(v)
            require(np.array_equal(np.sum([v['serial'] for v in local],axis=0),row['decode_reads_file_h2d'][1:]),
                    'original decode bill changed')
            pairs.extend(local)
        total={k:np.sum([v[k] for v in pairs],axis=0).tolist() for k in pairs[0]}
        cells[b]=dict(pairs=pairs,total=total,passes=all(10*x>=y for x,y in zip(total['duplicate'],total['serial'])))
    return dict(qual=QUAL,panel=PANEL,cells=cells,advance=all(v['passes'] for v in cells.values()),
                measured_pair=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);a=p.parse_args()
    print(json.dumps(report(a.study),sort_keys=True))
