"""Screen per-layer resource/time dominance on two already verified orderings."""
import argparse,json
from pathlib import Path
from statistics import mean
from audit_projection_clock import PAIR,read
from harpq.projection_clock import classify

PROFILE='b0c9a00be7928b7f416eaf376f992b567eccb0c8e5afdef68290a27ce9a3cbaf'

def screen(root):
    v=read(root/'verified.json',PROFILE);by_layer=[[] for _ in range(32)];idx=0
    for b,order in enumerate(PAIR,1):
        obs={}
        for arm in order:
            raw=read(root/f'b{b}'/('decode-'+arm)/'result.json',v['pins'][idx],8<<20);idx+=1
            steps=raw['steps'][-6:]
            if [s['start'] for s in steps]!=list(range(18,24)):raise ValueError('different positions')
            obs[arm]=[[] for _ in range(32)]
            for s in steps:
                for i in range(32):
                    j=i*7+6;n=f'model.layers.{i}.mlp.down_proj'
                    k,_,f,h=s['base'][j];z,call,*_=s['projection_clock'][j]
                    if (k,z)!=(n,n):raise ValueError('wrong operator')
                    if arm=='queue':
                        _,rf,rh=s['down'][i];f+=rf;h+=rh
                    obs[arm][i].append((call[1]-call[0],f,h,s['sources'][j]))
        for i,(qs,fs) in enumerate(zip(obs['queue'],obs['full'],strict=True)):
            paired=list(zip(qs,fs,strict=True))
            by_layer[i].append(dict(same_tier=all(a[3]==b[3] for a,b in paired),
                host_ns=mean(a[0]-b[0] for a,b in paired),file_bytes=max(a[1]-b[1] for a,b in paired),
                h2d_bytes=max(a[2]-b[2] for a,b in paired)))
    found=[classify(*pair) for pair in by_layer]
    return dict(source=PROFILE,layers=by_layer,first=[i for i,x in enumerate(found) if x[0]],
                repeated=[i for i,x in enumerate(found) if x[1]])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args()
    print(json.dumps(screen(a.root),sort_keys=True,allow_nan=False))
