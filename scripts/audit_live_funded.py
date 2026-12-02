"""Portable self-feed, cross-budget, GPU/host admission, O_DIRECT and dense parity audit."""
import argparse
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from harpq.funded_live import compare_logits, routing_slots
from harpq.channel_bands import LEAF
from harpq.learned_bands import PACKED
from harpq.mixtral_wsl import verify_admission
from harpq.integrity import sha256_file
from harpq.w2_first import length

GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
CELL=length(4096,'t1')+32*sum(length(128,t) for t in ('t1','t2','t3'))


def check(value,reason):
    if not value:raise ValueError(reason)


def check_scope(x,seen):
    s=x['scope'];events=dict(line.split() for line in x['events'].splitlines())
    check(s.startswith('run-') and s not in seen and events['oom']==events['oom_kill']=='0','overlapping identity / OOM')
    seen.add(s);verify_admission(GPU,x['idle']);check(x['gpu']==GPU and x['bank']==PACKED,'hardware or packet identity')


def audit(root):
    ref=root/'oracle';seen=set();receipt=lambda p:json.loads((p/'result.json').read_text())
    o=receipt(ref);check_scope(o,seen);check(sha256_file(ref/'reference.npz')==o['output'],'oracle digest')
    with np.load(ref/'reference.npz',allow_pickle=False) as f:gold,routes=f['logits'],f['routes']
    check(gold.shape==(2,19,32000) and routes.shape==(2,19,32,23),'oracle shape')
    reports={};prior={};history=[];passed=True
    for row,gib,name in ((0,4,'live-b'),(0,2,'live-c'),(32,2,'live-d'),(32,4,'live-e')):
        p=root/name;x=receipt(p);check_scope(x,seen)
        check((x['row'],x['gib'])==(row,gib) and x['cap']==1728<<20 and 0<x['reserved']<=x['cap']
              and 0<x['host_peak']<=gib<<30 and x['embedding']==19*8192,'envelope')
        f=p/'scores.npy';check(sha256_file(f)==x['output'],'score digest')
        y=np.load(f,allow_pickle=False);result=compare_logits(y,gold[row//32],x['tokens'],x['generated'])
        if row in prior:check(prior[row]==(x['output'],x['tokens'],x['routes']),'cross-budget output or routes')
        else:prior[row]=(x['output'],x['tokens'],x['routes']);history.extend(x['tokens'])
        changed=[];steps=x['steps'];check(len(steps)==len(x['routes'])==19,'incomplete window')
        for pos,trace in enumerate(x['routes']):
            check(len(trace)==32,'incomplete layer trace')
            for i,v in enumerate(trace):
                ids=v['ids'];routing_slots(ids,ids)
                check(v['layer']==i and not v['faults'] and v['read']==23*4*LEAF and v['h2d']==23*CELL,'selected child accounting')
                if ids!=routes[row//32,pos,i].tolist():changed.append([pos,i])
            st=steps[pos];rd,up,slot=st['child'];parent,ph2d=st['parents']
            check((rd,up,slot)==(32*23*4*LEAF,32*23*CELL,32*224) and st['row']==8192 and
                  st['proc_read']>=rd+parent+8192 and st['ns']>0 and min(parent,ph2d)>=0,'guest-byte accounting')
        decode=steps[16:];result.update(route_disagreements=changed,generated=x['generated'],
            prefill_compute_s=sum(t['ns'] for t in steps[:16])/1e9,setup_s=x['setup_ns']/1e9,
            decode_ms=[round(t['ns']/1e6,2) for t in decode],guest_bytes=[t['proc_read'] for t in decode],
            weight_row_h2d=[sum((t['parents'][1],t['child'][1],8192)) for t in decode],
            host_peak=x['host_peak'],reserved=x['reserved'],score_sha=x['output'])
        reports[name]=result;passed &= result['pass']
    check(sha256(np.array(history,'<i8').tobytes()).hexdigest()==o['history'],'oracle consumed a different sequence')
    return dict(functional_pass=passed,runs=reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--out',type=Path);a=p.parse_args()
    doc=audit(a.root);raw=json.dumps(doc,sort_keys=True,allow_nan=False,indent=2)
    if a.out:
        with a.out.open('x') as fp:fp.write(raw+'\n')
    print(raw);raise SystemExit(0 if doc['functional_pass'] else 1)
