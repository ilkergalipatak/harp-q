"""Postprocess a frozen kernel panel: same physical GPU transfers, not just software counters."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from budget_scope import save
from check_packet_kernel import DENSE,ORDER,PRIOR,device
from embedding_row_pilot import require
from harpq.integrity import sha256_file

# One warm decode of the pinned 1152/1280 MiB cache placement. Native packets
# include their 20-byte header; 250 verified head slabs and one input row are separate.
COPIES={20+32*4352:26624,20+60*4352:2048,20+52*4352:2048,1<<20:250,16384:1}


def account(rows):
    require(len(rows)==len(COPIES) and {size:n for size,n,_ in rows}==COPIES and
            all(ns>0 for _,_,ns in rows),'physical H2D size/count/timing differs')
    return dict(total_bytes=sum(s*n for s,n,_ in rows),packet_copies=sum(n for s,n,_ in rows if s not in (1<<20,16384)),
                packet_h2d_ns=sum(ns for s,_,ns in rows if s not in (1<<20,16384)),
                head_h2d_ns=next(ns for s,_,ns in rows if s==1<<20),input_h2d_ns=next(ns for s,_,ns in rows if s==16384))


def run(study,prior,output):
    require(sha256_file(prior/'audit.json')==PRIOR and sha256_file(prior/'dense.json')==DENSE,'prior changed')
    expected=json.loads((prior/'audit.json').read_bytes())
    f=study/'audit.json';result=json.loads(f.read_bytes());samples=[]
    require(result['prior']==PRIOR and result['dense']==DENSE and len(result['panels']['device4']['runs'])==4,'wrong study')
    for mode,h in [('device',4),('clock',2),('clock',4)]:
        runs=result['panels'][f'{mode}{h}']['runs']
        for i,(arm,r) in enumerate(zip(ORDER,runs,strict=True)):
            d=study/f'{mode}{h}-{i}';raw=d/'run.json'
            require(sha256_file(raw)==r['report'] and sha256_file(d/'scores.npy')==expected[str(h)]['scores'],'scores changed')
            rec=json.loads(raw.read_bytes())
            require((rec['mode'],rec['host'],rec['arm'],rec['prior'],rec['scores'])==
                    (mode,h,arm,expected[str(h)]['report'],expected[str(h)]['scores']),'wrong model run')
            if mode!='device':continue
            sql=d/'trace.sqlite';require(sha256_file(sql)==r['sqlite'],'capture changed')
            require(device(sql,arm=='canonical')==r['value_ns'],'kernel activity changed')
            with closing(sqlite3.connect(sql.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
                ids=db.execute('SELECT DISTINCT globalPid,deviceId,contextId FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1').fetchall()
                kernels=db.execute('SELECT DISTINCT globalPid,deviceId,contextId FROM CUPTI_ACTIVITY_KIND_KERNEL').fetchall()
                require(len(ids)==1 and kernels==ids,'multiple or different contexts')
                rows=db.execute('SELECT bytes,count(*),sum(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY WHERE copyKind=1 GROUP BY bytes').fetchall()
                bytes_=account(rows)
            require(bytes_['total_bytes']==expected['4']['cases']['stream1152']['traffic']['decode']['h2d_per_forward'],
                    'GPU and weight ledgers differ')
            clocks=[[int(v.strip()) for v in sample.split(',')] for sample in r['clocks']]
            require(len(clocks)==2 and all(len(v)==2 and min(v)>0 for v in clocks),'missing range edge clocks')
            samples.append(dict(arm=arm,range_edge_mhz=clocks,**bytes_))
    save(output,dict(audit=sha256_file(f),pinned_dense=DENSE,runs=samples,edge_matched=[
        len({tuple(t) for v in pair for t in v['range_edge_mhz']})==1 for pair in (samples[:2],samples[2:])]))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('study','prior','output'):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.study,a.prior,a.output)
