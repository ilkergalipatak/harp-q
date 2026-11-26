"""Replay all shape/order/clock checks against immutable Nsight Systems SQLite exports."""
import argparse
import json
from pathlib import Path
import sqlite3

from harpq.integrity import sha256_file
from harpq.resident_w4 import SHAPES
from harpq.w4_device_trace import interval,require,verdict


def wall(path,r,k):
    banks=32 if r==k else 8;lines=path.read_text().splitlines()
    geom=[list(map(int,v.split()[1:])) for v in lines if v.startswith('geometry ')]
    n=r*k
    require(len(geom)==1 and geom[0][:3]==[r,k,banks] and geom[0][4:]==[n//2+n//32,n//32*18,n//32*20]
            and 0<2*geom[0][3]<banks*min(geom[0][4:]) and lines.count('all_bank_outputs_exact')==1,
            'fixture, payload, cache size or output validation mismatch')
    order=((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1))
    expected=[f'w4/{rep}/{(step+rep)%2}/{arm}' for rep,arms in enumerate(order) for step in range(2) for arm in arms]
    parts=[v.split() for v in lines if v.startswith('w4/')]
    require([v[0] for v in parts]==expected,'incomplete or reordered bursts')
    out={}
    for label,*v in parts:
        ns,s0,m0,s1,m1=map(int,v)
        require(min(ns,s0,m0,s1,m1)>0,'no elapsed time or device clock')
        out[label]=dict(wall=ns,clocks=[s0,m0,s1,m1])
    return out


def clocks_match(b):
    return len({tuple(v['clocks'][off:off+2]) for v in b for off in (0,2)})==1


def shape(root,r,k,*,wide=False,lane_table=False):
    plain=wall(root/'plain.log',r,k);trace=wall(root/'trace.log',r,k)
    f=root/'trace.sqlite';require(f.is_file(),'missing trace')
    with sqlite3.connect(f.as_uri()+'?mode=ro',uri=True) as db:
        cols={t[1] for t in db.execute('pragma table_info(NVTX_EVENTS)')}
        expr='coalesce(text,(select value from StringIds where id=textId))' if 'textId' in cols else 'text'
        rows=[(lo,hi,name) for lo,hi,name in db.execute(f'select start,end,{expr} from NVTX_EVENTS order by start')
              if name and name.startswith('w4/')]
        require([n for _,_,n in rows]==list(trace),'NVTX order differs from workload')
        for lo,hi,label in rows:
            trace[label].update(interval(db,lo,hi,int(label.rsplit('/',1)[1]),256,
                                         wide_rows=r if wide or lane_table else None,lane_table=lane_table))
    result={}
    for mode in (0,1):
        ratios=[];whole=[];walls=[];matched=[]
        for rep in range(6):
            keys=[f'w4/{rep}/{mode}/{arm}' for arm in range(3)]
            a,b,c=(trace[key] for key in keys);pa,pb,pc=(plain[key] for key in keys)
            ratios.append(min(b['multiply'],c['multiply'])/a['multiply'])
            whole.append(min(b['total'],c['total'])/a['total'])
            walls.append(min(pb['wall'],pc['wall'])/pa['wall'])
            matched.append(clocks_match([a,b,c]) and clocks_match([pa,pb,pc]))
        result[['hot','rotating'][mode]]=dict(multiply_ratios=ratios,all_device_ratios=whole,plain_ratios=walls,
                matched_clock_snapshots=matched,observed_verdict=verdict(ratios,matched))
    return dict(result=result,plain=plain,trace=trace,sqlite=sha256_file(f))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('out',type=Path)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--wide',action='store_true',help='require the direct 64-lane W4 kernel')
    group.add_argument('--lane-table',action='store_true',help='require the warp table kernel')
    a=p.parse_args()
    data={f'{r}x{k}':shape((a.study/f'{r}x{k}').resolve(),r,k,wide=a.wide,lane_table=a.lane_table) for r,k in SHAPES}
    with a.out.open('x') as f:json.dump(data,f,sort_keys=True,allow_nan=False)
