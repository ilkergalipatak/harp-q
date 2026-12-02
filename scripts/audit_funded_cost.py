"""Reprice the closed-loop controls, partition diagnostic clocks, and apply the frozen speed gate."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
from audit_live_funded import CELL, check, check_scope
from harpq.channel_bands import LEAF
from harpq.funded_cost import paired_clock
from harpq.funded_live import compare_logits,routing_slots
from harpq.integrity import sha256_file


def receipt(p):
    return json.loads((p/'result.json').read_text())


def audit(root, prior):
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-live-funded.sha256'
    pins={n:h for h,n in (v.split() for v in ledger.read_text().splitlines())}
    seen=set();report={'profiles':{},'cells':{},'oracle':{},'accepted':True}
    sig={};hist={};gold=root/'oracle'
    orc=receipt(gold);check_scope(orc,seen)
    check(sha256_file(gold/'reference.npz')==orc['output'],'oracle output SHA')
    with np.load(gold/'reference.npz',allow_pickle=False) as f:oz,oroutes=f['logits'],f['routes']
    check(oz.shape==(2,27,32000) and oroutes.shape==(2,27,32,23),'long oracle shape')

    def baseline(row,cap):
        n={(0,4):'live-b',(0,2):'live-c',(32,2):'live-d',(32,4):'live-e'}[row,cap]
        p=prior/n
        check(sha256_file(p/'result.json')==pins[n+'/result.json'],'sealed receipt')
        r=receipt(p);check(sha256_file(p/'scores.npy')==r['output'],'sealed native outputs')
        return r,np.load(p/'scores.npy',allow_pickle=False)

    for cap in (2,4):
        p=root/f'clock{cap}';x=receipt(p);check_scope(x,seen);ref,_=baseline(0,cap)
        check(x['output']==ref['output']==sha256_file(p/'scores.npy') and x['routes']==ref['routes'] and
              x['tokens']==ref['tokens'] and len(x['profiles'])==3,'profile changed result')
        for k,v in enumerate(x['profiles'],16):
            c=v['calls'];z=v['ns']
            check(sum(z.values())==x['steps'][k]['ns'] and min(z.values())>=0 and
                  (c['child_read'],c['child_check'],c['child_h2d'],c['project'],c['parent'],c['parent_h2d'])==(736,736,32,256,224,96)
                  and all((c[j]>0)==(cap==2) for j in ('parent_load','parent_read','parent_sha')),'clock conservation')
        report['profiles'][str(cap)]={k:float(np.mean([v['ns'][k] for v in x['profiles']])/1e6) for k in z}

    for row,cap in ((0,4),(0,2),(32,2),(32,4)):
        ref,refz=baseline(row,cap);arms={};over=[]
        for mode in ('plain','ahead'):
            p=root/f'x-{row}-{cap}-{mode}';x=receipt(p);check_scope(x,seen);arms[mode]=x
            check((x['row'],x['gib'],x['mode'],x['profiles'])==(row,cap,mode,[]) and
                  (x['bank'],x['kernel'],x['manifest'],x['prompt'],x['cap'],x['cache_bytes'],x['cold'])==
                  tuple(ref[k] for k in ('bank','kernel','manifest','prompt','cap','cache_bytes','cold')),'changed deployment')
            check(0<x['host_peak']<=cap<<30 and 0<x['reserved']<=x['cap'] and x['embedding']==27*8192,'memory or embedding')
            y=np.load(p/'scores.npy',allow_pickle=False)
            check(sha256_file(p/'scores.npy')==x['output'] and np.array_equal(y[:19],refz) and
                  x['tokens'][:19]==ref['tokens'] and x['routes'][:19]==ref['routes'] and
                  len(x['steps'])==len(x['routes'])==27,'sealed prefix or horizon')
            cmp=compare_logits(y,oz[row//32],x['tokens'],x['generated'])
            check(cmp['pass'],'long oracle mismatch')
            ds=[]
            for pos,(tr,t) in enumerate(zip(x['routes'],x['steps'],strict=True)):
                check(len(tr)==32,'missing layer')
                for i,v in enumerate(tr):
                    ids=v['ids'];routing_slots(ids,ids)
                    check(v['layer']==i and not v['faults'] and v['read']==23*4*LEAF and v['h2d']==23*CELL,'optional accounting')
                    if ids!=oroutes[row//32,pos,i].tolist():ds.append([pos,i])
                b,h=t['parents'];rd,hd,mt=t['child']
                check((rd,hd,mt,t['row'])==(32*23*4*LEAF,32*23*CELL,32*224,8192) and
                      t['proc_read']>=b+rd+8192 and t['ns']>0 and
                      (pos==0 or [b,h]==ref['steps'][-1]['parents']),'process/weight ledger')
                if mode=='ahead':
                    pairs=t['overlap'];check(len(pairs)==32 and all(0<=o<=min(a,c) for a,c,o in pairs),'overlap bounds')
                    if pos>=16:over.append(sum(v[2] for v in pairs)/1e6)
            check(not ds,'oracle routing disagreement')
            report['oracle'][str(row)]=cmp
            check(sig.setdefault(row,x['output'])==x['output'] and hist.setdefault(row,x['tokens'])==x['tokens'],'cross-budget scores')
        a,b=arms.values()
        check(a['routes']==b['routes'] and a['output']==b['output'] and a['staging']<=b['staging']<=a['staging']+(8<<20) and
              all([v[k] for k in ('parents','child','row')]==[w[k] for k in ('parents','child','row')]
                  for v,w in zip(a['steps'],b['steps'],strict=True)),'different work in paired clock')
        result=paired_clock(*[[t['ns'] for t in arm['steps'][16:]] for arm in (a,b)])
        result.update(overlap_ms=float(np.mean(over)),host_peak=[q['host_peak'] for q in (a,b)],
                      cuda_reserved=[q['reserved'] for q in (a,b)],staging_bytes=[a['staging'],b['staging']],
                      warm_guest=[min(t['proc_read'] for t in b['steps'][16:]),max(t['proc_read'] for t in b['steps'][16:])])
        report['cells'][f'{row}-{cap}']=result;report['accepted'] &= result['passes']
    check(sha256(np.asarray([hist[i] for i in (0,32)],'<i8').tobytes()).hexdigest()==orc['history'],'wrong oracle history')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args();s=json.dumps(audit(a.root,a.prior),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(s+'\n')
    print(s)
