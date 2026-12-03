"""Reproduce rejected and diagnostic receipts without promoting them to witnesses."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from wave_device import join_device


def load(p):return json.loads(p.read_bytes())


def audit(initial,diag,lease,parent):
    reference=parent/'early.0'
    full=(reference/'scores.f32').read_bytes()
    assert sha256(full).hexdigest()=='f31b398c55d1d6d22ada619e0cae5cbc9ef4547e49beb11321fbc5bce36c0672'
    rows=load(reference/'worker.json')['rows'];step=rows[1]['steps'][0]
    assert rows[1]['row']==40
    rejected={}
    for name,d in [('materialized',initial/'w.serial'),('diagnostic',diag),('lease',lease/'w.serial')]:
        partial=(d/'scores.f32').read_bytes()
        assert len(partial)==1280000 and full.startswith(partial)
        scope=load(d/'scope.json');assert scope['status']!=0 and not (d/'worker.json').exists()
        rejected[name]=dict(prefix=len(partial),scope=scope['after'])
    old=load(diag/'failed-step.json')
    assert (old['row'],old['step'],old['expected_bill'])==(40,0,step['guest'])
    assert old['differences']=={'guest':[step['guest'],old['actual_guest']]}
    new=load(lease/'w.serial/rejected-step.json');assert all(new[k]==step[k] for k in new if k!='guest')
    rejected['diagnostic']['extra']=old['actual_guest']-step['guest']
    rejected['lease']['extra']=new['guest']-step['guest']
    assert all(rejected[k]['extra']>0 for k in ('diagnostic','lease'))
    probes={}
    for k in ('default','bounded'):
        d=lease/('probe.'+k);v=load(d/'memory-probe.json');sc=load(d/'scope.json')
        work=load(d/'worker.json')
        assert (d/'scores.f32').read_bytes()==full and sc['status']==0
        assert len(work['rows'])==len(rows)==3
        for a,b in zip(work['rows'],rows,strict=True):
            assert a['row']==b['row'] and len(a['steps'])==len(b['steps'])==9
            for x,y in zip(a['steps'],b['steps'],strict=True):
                assert x['hashes']==y['hashes'] and (a['warm'] or x['guest']==y['guest'])
        assert v['guest']==v['preadv']==sum(x[2] for x in v['tasks'])==step['guest']
        assert all(x[1]==x[2] and not x[3] for x in v['tasks'])
        probes[k]=dict(prefill=v['guest'],peak=sc['after']['peak'],high=sc['after']['events']['high'],
                       sha=sha256(full).hexdigest())
    d=lease/'probe.default'
    gpu=[(int(a),int(b),int(n),k) for a,b,n,k in (l.split() for l in (d/'gpu.tsv').read_text().splitlines())]
    stamps=[json.loads(l)[1] for l in (d/'tickets.jsonl').read_text().splitlines()][9:]
    addr=[json.loads(l) for l in (d/'addresses.jsonl').read_text().splitlines()]
    late=[];count=0
    for a,tickets in zip(addr,stamps,strict=True):
        devices=join_device([q for q in gpu if a[2]<=q[0]<a[3]],4<=a[1]<=6)
        for v in tickets:
            s,e=devices[v['row'],2];assert v['joined']<=s<e;count+=1
            if e>v['released']:late.append(e-v['released'])
    assert count==2688 and late
    return dict(rejected=rejected,diagnostic=probes,device_groups=count,late=len(late),max_late_ns=max(late))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(audit(*map(Path,sys.argv[1:])),sort_keys=True))
