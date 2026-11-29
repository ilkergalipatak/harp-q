"""Replay from per-target losses, sealed inputs and file receipts, without PyTorch or weights."""
import argparse,json,math
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_anchor_allocation import SEAL as FIRST,compare,GGUF
from audit_anchor_blocks import SEAL as SECOND,GPU
from audit_k_anchor import need,MAPPING,MANIFEST
from harpq.anchor_confirmation import SEAL as THIRD,EXECUTABLE
from harpq.integrity import sha256_file
from harpq.k_tail import panel_passes
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission

SEAL='a339f702e53c69e7ca87b28715f5596e8cd321fc9586446447af9f2c45ac1264'
CERT='0f01a0b2daa907c24b5b2655b60367a86c5bf29992881e838c06aef9d2fc7519'


def bounded(p,h):return json.loads(bound_bytes(p,h,1<<20))


def npfile(p,h):return np.load(BytesIO(bound_bytes(p,h,1<<20)),allow_pickle=False)


def check_ids(a):
    seal=bounded(a.root/'panels/seal.json',SEAL);seen=set()
    spans={'fit':[(i*2811494//512-64,i*2811494//512+65) for i in range(1,512)],'wiki':[],'play':[]}
    def grams(arr):return {tuple(r[i:i+12]) for r in arr for i in range(len(r)-11)}
    for folder,digest in [(a.old,FIRST),(a.prior,SECOND),(a.confirm,THIRD)]:
        meta=bounded(folder/'seal.json',digest)
        for n,v in meta.get('panels',meta).items():
            arr=npfile(folder/(n+'.npy'),v.get('file',v.get('ids')))
            seen.update(grams(arr));spans[n if n in ('wiki','play') else 'fit'].extend((s,s+65) for s in v['starts'])
    out={}
    for k,count,seed in [('fit',32,620311),('wiki',64,620312),('play',64,620313)]:
        v=seal[k];arr=npfile(a.root/'panels'/(k+'.npy'),v['file'])
        need(arr.shape==(count,65) and arr.dtype==np.int64 and len(v['starts'])==count and v['seed']==seed,'panel shape')
        for row,s in zip(arr,v['starts'],strict=True):
            g=grams([row]);need(not g&seen and all(hi+64<=s or s+129<=lo for lo,hi in spans[k]),'overlapping panels')
            spans[k].append((s,s+65));seen.update(g)
        out[k]=arr
    return seal,out


def audit(a):
    seal,ids=check_ids(a);m=bounded(a.manifest,MANIFEST)['index']
    names=[f'blk.{i}.{role}.weight' for i in range(32) for role in MAPPING]
    tails=sorted(n for n in names if m[n]['kind']=='Q6_K')
    need(len(tails)==32,'wrong tail inventory');root=a.root/'out';fit=root/'fit';test=root/'holdout'
    pol=bounded(fit/'policy.json',a.policy);source={}
    need(pol['manifest']==MANIFEST and pol['seal']==SEAL,'wrong policy inputs')
    def ledger(n,depth):
        kind=m[n]['kind'];r,c=m[n]['shape']
        widths={'Q4_K':[80,64],'Q6_K':[82,64,64]}[kind]
        payload=[r*c//256*w for w in widths[:depth]]
        file=sum(4096+4096*((v+4095)//4096) for v in payload)
        need(file==sum(m[n]['size'][:depth]),'bad manifest ledger')
        return [n,depth,file,sum(payload)]
    def record(folder,cohort,tag,omit):
        p=folder/(tag+'.json');r=json.loads(p.read_bytes());verify_admission(GPU,r['idle'])
        need((r['split'],r['tag'],r['omit'],r['seal'],r['panel'],r['manifest'],r['gpu'],r['certificate'])==
             (cohort,tag,sorted(omit),SEAL,seal[cohort]['file'],MANIFEST,GPU,CERT),'wrong measurement identity')
        bill=[ledger(n,3 if n in tails and n not in omit else 2) for n in names]
        need(bill==r['traffic'] and r['aux']==[ledger('token_embd.weight',2),ledger('output.weight',3)],'packet reads')
        mat=npfile(folder/(tag+'.npy'),r['targets'])
        need(mat.dtype==np.float64 and mat.shape==(len(ids[cohort]),64) and np.isfinite(mat).all()
             and np.allclose(mat.mean(1),r['windows'],rtol=0,atol=1e-11),'per-target scores')
        source[cohort+':'+tag]=sha256_file(p)
        return mat.mean(1),[sum(v[j] for v in bill) for j in (2,3)]
    full,_=record(fit,'fit','full',[])
    delta={n:float((record(fit,'fit',n,[n])[0]-full).mean()) for n in tails}
    expected=[];control=[]
    for role in ('attn_v','ffn_down'):
        order=sorted((n for n in tails if n.split('.')[2]==role),key=lambda n:(delta[n],int(n.split('.')[1])))
        need(len(order)==16,'role inventory');expected.extend(order[:8]);control.extend(order[8:])
    pred=sum(delta[n] for n in expected)
    need(pol['omit']==sorted(expected) and pol['control']==sorted(control) and abs(pol['predicted']-pred)<1e-12
         and pol['fit']=={n:source['fit:'+n] for n in ['full',*tails]},'fit does not produce this policy')
    joint,_=record(fit,'fit','joint',expected)
    summary={};bills={}
    for k in ('wiki','play'):
        rows={}
        for tag,omit in [('full',[]),('chosen',expected),('control',control)]:
            path=test/tag
            view=json.loads((path/'view.json').read_bytes())
            manifest=bounded(a.manifest,MANIFEST)
            visible={'manifest.json',*manifest['norms']}
            for n,v in m.items():
                d=len(v['sha'])-(n in omit);visible.update(f'{n}.{i}' for i in range(d))
            need(view==dict(arm=tag,policy=a.policy,visible=sorted(visible),omit=sorted(omit)),'visible file mismatch')
            rows[tag],bill=record(path,k,k+'-'+tag,omit)
            need(bill==bills.setdefault(tag,bill),'cross-panel bill mismatch')
        ext=a.root/'external';r=json.loads((ext/(k+'.json')).read_bytes())
        verify_admission(GPU,r['idle'])
        need([r[n] for n in ('gpu','gguf','exe','panel')]==[GPU,GGUF,EXECUTABLE,seal[k]['file']],'external source')
        rows['external']=np.asarray(r['windows']);halves=[]
        for i,h in enumerate(r['reports']):
            folder=ext/f'{k}-{i}';part=bounded(folder/'report.json',h)
            np.testing.assert_array_equal(npfile(ext/f'{k}-{i}.npy',part['ids']),ids[k][32*i:32*i+32])
            need(part['gguf']==GGUF and part['exe']==EXECUTABLE and part['mode']=='q4_k_m'
                 and sha256_file(folder/'stderr')==part['stderr'] and 'offloaded 33/33 layers to GPU' in
                 (folder/'stderr').read_text(),'conventional offload')
            halves.extend(part['windows'])
        need(len(halves)==64 and halves==r['windows'] and np.allclose(halves,r['replay'],rtol=0,atol=1e-11),'raw control')
        source[k+':external']=sha256_file(ext/(k+'.json'))
        comparisons={n:compare(rows['chosen'],rows[n]) for n in ('full','control','external')}
        summary[k]=dict(comparisons=comparisons,ppl={n:math.exp(float(np.mean(w))) for n,w in rows.items()},
                        passed=panel_passes(*(comparisons[n]['upper'] for n in ('full','external','control'))))
    need(bills['chosen']==bills['control']==[4061462528,4059561984] and bills['full']==[4187357184,4185391104],
         'preset budget not met')
    return dict(manifest=MANIFEST,seal=SEAL,policy=a.policy,omitted=sorted(expected),sensitivity=delta,
                predicted_fit=pred,observed_fit=float((joint-full).mean()),panels=summary,bills=bills,source=source,
                advance=all(v['passed'] for v in summary.values()),performance='not measured')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','manifest','old','prior','confirm'):p.add_argument(n,type=Path)
    p.add_argument('policy');a=p.parse_args()
    print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
