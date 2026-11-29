"""Portable independent ledger for the sealed two-corpus residual-allocation pilot."""
import argparse,json,math
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from audit_mistral_anchor import MANIFEST,ARCHIVE,inventory,check

PLAN='d12185634b6e1e5ab3d36d00f0fd9774e11640fd05287619d141934d4f99b079'
SEAL='8c0223d1a2e2bd954fca0f45bac214352f32d6ddacd0a158652d626a4bb5e3d6'
GGUF='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'


def compare(candidate,baseline):
    x,y=(np.asarray(t,dtype='f8') for t in (candidate,baseline))
    if x.shape!=(64,) or y.shape!=x.shape or not np.isfinite([x,y]).all():
        raise ValueError('not a matched loss panel')
    d=x-y
    sims=np.random.default_rng(620300).choice((d[::2]+d[1::2])/2,(10000,32)).mean(1)
    return dict(mean=float(d.mean()),upper=float(np.quantile(sims,.95)),wins=int((d<0).sum()))


def decide(c):
    return dict(w6=c['w6']['mean']<=-.005 and c['w6']['upper']<0,
                location=c['rotated']['upper']<0,external=c['q4']['upper']<=math.log1p(.01))


def audit(a):
    def read(path):return json.loads(path.read_bytes())
    m=json.loads(bound_bytes(a.manifest,MANIFEST,1<<20))['matrices']
    ref=json.loads(bound_bytes(a.archive,ARCHIVE,1<<20))['arms']['q4_k_m']['windows']
    plan=json.loads(bound_bytes(a.root/'plan.json',PLAN,1<<20))
    seal=json.loads(bound_bytes(a.root/'panels/seal.json',SEAL,65536))
    rows={}
    for panel,meta in seal.items():
        p=a.root/'panels'/(panel+'.npy')
        check(sha256_file(p)==meta['file'],'token file')
        rows[panel]=np.load(p,allow_pickle=False)
        check(rows[panel].shape==((16 if panel=='cal' else 64),65) and rows[panel].dtype==np.int64,'token matrix')
    grams=set()
    for key in ('cal','wiki','play'):
        for row in rows[key]:
            g={row[i:i+12].tobytes() for i in range(54)}
            check(not grams.intersection(g),'reused text');grams.update(g)
    keys=sorted(m);wanted=plan['depths'];cap=inventory(m,'3')['read']
    tables={};bill={}
    for arm in ('w6','w8','selected','rotated'):
        blob=(a.root/'score'/(arm+'.bin')).read_bytes()
        check(len(blob)==len(keys)==224,'depth table')
        ds=dict(zip(keys,blob));tables[arm]=ds
        file=payload=0
        for n in keys:
            _,_,layer,op=n.split('.',3)
            d={'selected':wanted[n],'w6':3,'w8':4,'rotated':wanted[f'model.layers.{(int(layer)+13)%32}.{op}']}[arm]
            check(ds[n]==d and d in (2,3,4),'incorrect placement')
            r,c=m[n]['shape'];payload+=r*c//64+d*r*c//4
            file+=sum(m[n]['size'][:d])
        bill[arm]=dict(file=file,h2d=payload,table=len(blob))
    check(bill['rotated']==bill['selected'] and bill['selected']['file']==plan['bytes']<=cap,'unequal budgets')
    # Independent reverse-order, at-most-budget recurrence (runner used exact-cost DP + traceback).
    unit=math.gcd(*(m[n]['size'][2] for n in keys));base=inventory(m,'2')['read']
    dp=np.zeros((cap-base)//unit+1)
    for n in reversed(keys):
        a2,b,c=plan['errors'][n]; k=m[n]['size'][2]//unit
        check(m[n]['size'][3]==m[n]['size'][2] and np.isfinite([a2,b,c]).all(),'cost lattice')
        v=dp+a2;v[k:]=np.minimum(v[k:],dp[:-k]+b)
        v[2*k:]=np.minimum(v[2*k:],dp[:-2*k]+c);dp=v
    achieved=sum(plan['errors'][n][wanted[n]-2] for n in keys)
    check(abs(achieved-dp[-1])<1e-12 and abs(achieved-plan['objective'])<1e-12,'nonoptimal calibration placement')
    old=read(a.root/'external/replay.json')
    check(old['gguf']==GGUF and old['panel']=='8b24d039a9a6a473d0a0fc17f9111ea337e32d21525ba2d1d49357f38667fa95'
          and max(abs(np.array(old['windows'])-ref))==old['max_old_delta']<=.002,'conventional replay')
    result={}
    for key in ('wiki','play'):
        records={'q4':read(a.root/'external'/(key+'.json'))}
        ex=records['q4']
        check(ex['gguf']==GGUF and ex['executable']==old['executable'],'conventional identity')
        for arm in tables:
            v=read(a.root/'score'/f'{key}-{arm}.json');records[arm]=v
            check(v['read']==bill[arm]['file'] and v['h2d']==bill[arm]['h2d'] and v['arm']==arm
                  and v['plan']==PLAN and v['manifest']==MANIFEST and v['calls']==224 and
                  v['table']==sha256_file(a.root/'score'/(arm+'.bin')),'unmatched compute/traffic')
        for v in records.values():
            check(v['panel']==seal[key]['file'] and v['gpu']=='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
                  and abs(np.mean(v['windows'])-v['nll'])<1e-12 and abs(math.exp(v['nll'])/v['ppl']-1)<1e-12,'scores')
        comparisons={k:compare(records['selected']['windows'],records[k]['windows']) for k in ('q4','w6','w8','rotated')}
        result[key]=dict(comparisons=comparisons,gates=decide(comparisons),ppl={k:v['ppl'] for k,v in records.items()})
    return dict(manifest=MANIFEST,plan=PLAN,seal=SEAL,bills=bill,panels=result,q4_replay_delta=old['max_old_delta'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','manifest','archive'):p.add_argument(k,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
