"""Replay the training screen from bounded files without model weights, CUDA or PyTorch."""
import argparse,json,math
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_k_tail import bounded,npfile,need,FIRST,SECOND,THIRD,SEAL as FOURTH,MANIFEST,MAPPING,CERT,GPU
from audit_anchor_allocation import compare
from harpq.k_fill import encode_offset,screen_choice
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.mistral_mixed import TRAIN_SHA

SEAL='3cd40cabbd176dd6ef6967fef7beff3d08145ccdba2179a37ad6744d800016dd'
POLICY='0535bf9e260a5f89f00ea80b2002e19ccbbd7670274d86cc3b576faa7c3f84a6'


def verify_ids(a,seal,previous=(FIRST,SECOND,THIRD,FOURTH),seeds=(620321,620322)):
    seen=set();spans=[(i*2811494//512-64,i*2811494//512+65) for i in range(1,512)]
    def grams(row):return {row[i:i+12].tobytes() for i in range(len(row)-11)}
    for p,h in zip(a.prior,previous,strict=True):
        m=bounded(p/'seal.json',h)
        for n,v in m.get('panels',m).items():
            rows=npfile(p/(n+'.npy'),v.get('file',v.get('ids')))
            for row in rows:seen.update(grams(row))
            if n not in ('wiki','play'):spans.extend((s,s+65) for s in v['starts'])
    for n,count,seed in [('fit',32,seeds[0]),('screen',64,seeds[1])]:
        v=seal[n];rows=npfile(a.root/'panels'/(n+'.npy'),v['file'])
        need(rows.shape==(count,65) and rows.dtype==np.int64 and v['source']==TRAIN_SHA and
             v['seed']==seed and len(v['starts'])==count,'panel')
        for i,(s,row) in enumerate(zip(v['starts'],rows,strict=True)):
            g=grams(row)
            need(i*2811494//count<=s and s+65<=(i+1)*2811494//count and not seen&g and
                 all(hi+64<=s or s+129<=lo for lo,hi in spans),'overlap or wrong stratum')
            seen.update(g);spans.append((s,s+65))


def audit(a):
    seal=bounded(a.root/'panels/seal.json',SEAL);verify_ids(a,seal)
    drop=bounded(a.policy,POLICY)['omit'];m=bounded(a.manifest,MANIFEST)['index']
    names=[f'blk.{i}.{role}.weight' for i in range(32) for role in MAPPING];out=a.root/'out'
    def ledger(n,d):
        v=m[n];r,c=v['shape']
        widths={'Q4_K':[80,64],'Q6_K':[82,64,64]}[v['kind']][:d]
        bodies=[r*c//256*s for s in widths];sizes=[4096+4096*((s+4095)//4096) for s in bodies]
        need(sizes==v['size'][:d],'wrong projection manifest');return [n,d,sum(sizes),sum(bodies)]
    f=out/'fit/run';fitpath=f/'fit.json';fitsha=sha256_file(fitpath);coeff={};side=[];saturated=0;zeros=0
    for n in drop:
        r=m[n]['shape'][0]
        with np.load(f/(n+'.npz'),allow_pickle=False) as acc:
            c,e=acc['cross'],acc['energy']
        need(c.shape==e.shape==(r,) and np.isfinite([c,e]).all() and min(e)>=0 and
             not np.any((e==0)&(c!=0)),'invalid fitted samples')
        result=np.zeros(r);live=e>0;result[live]=c[live]/e[live]
        saturated+=int(np.count_nonzero((result < -2)|(result > 1)));zeros+=int((~live).sum())
        raw=encode_offset(n,m[n]['sha'][1],result.clip(-2,1).astype('<f2'))
        coeff[n]=sha256(raw).hexdigest();side.append([n,len(raw),2*r])
    losses={};bills={};sources={}
    for arm in ('fit','full','base','half','learned'):
        path=out/arm/'run';report=path/(arm+'.json');v=json.loads(report.read_bytes());sources[arm]=sha256_file(report)
        verify_admission(GPU,v['idle']);isfit=arm=='fit';split='fit' if isfit else 'screen'
        need([v[n] for n in ('tag','gpu','seal','policy','manifest','cert','panel')]==
             [arm,GPU,SEAL,POLICY,MANIFEST,CERT,seal[split]['file']],'run identity')
        bill=[]
        for n in names:
            if isfit and n in drop:bill.extend(ledger(n,d) for d in [2,3,2])
            else:bill.append(ledger(n,2 if arm!='full' and n in drop else len(m[n]['sha'])))
        need(v['traffic']==bill and v['aux']==[ledger('token_embd.weight',2),ledger('output.weight',3)],'JIT ledger')
        need(sorted(v['side'])==(sorted(side) if arm=='learned' else []) and
             v['coeff']==(coeff if arm in ('fit','learned') else {}) and
             v['fit']==(fitsha if arm=='learned' else None),'sidecar identity')
        loss=npfile(path/'loss.npy',v['loss'])
        need(loss.shape==((32 if isfit else 64),64) and loss.dtype==np.float64 and np.isfinite(loss).all() and
             np.allclose(loss.mean(1),v['windows'],atol=1e-11,rtol=0),'target scores')
        if not isfit:
            losses[arm]=loss.mean(1)
            bills[arm]=[sum(t[j] for t in bill)+sum(t[j-1] for t in v['side']) for j in (2,3)]
    # The developer learned arm also reads fit.json (host only) once at startup.
    meta_size=fitpath.stat().st_size
    need(all(bills[n][0]+(meta_size if n=='learned' else 0)<bills['full'][0] and
             bills[n][1]<bills['full'][1] for n in ('half','learned')),'no actual byte savings')
    cmp={n+'-'+ref:compare(losses[n],losses[ref]) for n,ref in [
        ('half','full'),('half','base'),('learned','full'),('learned','base'),('learned','half'),('base','full')]}
    choice=screen_choice(*(cmp[n]['upper'] for n in ('half-full','half-base','learned-full','learned-base','learned-half')))
    return dict(choice=choice,ppl={n:math.exp(w.mean()) for n,w in losses.items()},comparisons=cmp,
                bills=bills,extra_fit_metadata=meta_size,side=[sum(t[j] for t in side) for j in (1,2)],
                zero_energy=zeros,clipped=saturated,rows=sum(m[n]['shape'][0] for n in drop),
                fit=fitsha,seal=SEAL,policy=POLICY,sources=sources,performance='not measured')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','policy','manifest'):p.add_argument(n,type=Path)
    p.add_argument('prior',nargs=4,type=Path)
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
