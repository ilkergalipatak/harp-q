"""Recompute all upper-prefix test scores from raw logits, including both conventional controls."""
import argparse
from pathlib import Path

import numpy as np
from audit_compact_budget import bound,read,require
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.upper_holdout import UPPER_PROTOCOL,upper_gate,upper_starts
from harpq.w4_confirmation import PROTOCOL,check_native
from run_mistral_pilot import save
from score_llama_control import GGUF,Q6
from score_upper_holdout import EXE,LIB,FAMILY
from freeze_upper_holdout import SUFFIX


def cuda_losses(d,file,row,ids):
    y=np.load(bound(d/(file+'logits.npy'),row['logits']),mmap_mode='r',allow_pickle=False)
    require(y.shape==(len(ids),64,32000),'missing vocabulary row')
    v=token_losses(y,ids[:,1:])
    g=np.load(bound(d/(file+'nll.npy'),row['nll']),allow_pickle=False)
    require(g.shape==v.shape and g.dtype==np.float32 and np.allclose(v,g,atol=2e-5,rtol=2e-5),
            'GPU and independent NLL differ')
    return v,y[:1,:5].copy()


def audit(a):
    root=a.root;inputs=root/'inputs';p=read(bound(inputs/'protocol.json',UPPER_PROTOCOL))
    prior=read(bound(a.prior/'inputs/protocol.json',PROTOCOL))
    bound(a.prior/'clean-suffix.json',SUFFIX);bound(a.library,LIB)
    fam=read(bound(a.prior/'family/family.json',FAMILY))
    bound(a.prior/'family/weights/manifest.json',fam['manifest'])
    require(p['starts']==upper_starts(prior['corpus'],prior['excluded'],prior['starts'])
            and (p['prior'],p['family'],p['calibration'])==(PROTOCOL,FAMILY,SUFFIX),'bad test coordinates')
    ids=np.load(bound(inputs/'ids.npy',p['ids']),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64,'invalid inputs')
    losses={};spots={};errors={};reports={}
    for arm in ('old','repaired','native'):
        d=root/arm;r=read(d/'report.json');reports[arm]=sha256_file(d/'report.json')
        keys=('3','4') if arm=='old' else ('2','3','4')
        require((r['mode'],r['source'],r['ids'],r['family'],r['library'],r['device'])==
                (arm,RECEIPT_SHA,p['ids'],FAMILY,LIB,'NVIDIA GeForce RTX 4090') and set(r['data'])==set(keys),
                'different packet model or incomplete prefixes')
        for k in keys:
            s=r['data'][k];n=int(k);require(s['calls']==224,'missing projection')
            if arm=='native':
                y=np.load(bound(d/f'p{k}-logits.npy',s['logits']),allow_pickle=False)
                io=dict(requests=11776*n,chunks=11776*n,ssd_physical=1897922560*n,weight_h2d=1854117888*n,
                        gpu_hits=0,ram_hits=0)
                errors[k]=check_native(s,y,spots[k],io)
            else:
                v,gold=cuda_losses(d,'p'+k+'-',s,ids);losses[arm+k]=v
                if arm=='repaired':spots[k]=gold
    for arm in ('original','q4_k_m','q6_k'):
        rows=[]
        for j,h in enumerate(p['halves']):
            x=np.load(bound(inputs/f'half{j}.npy',h),allow_pickle=False)
            require(np.array_equal(x,ids[j*32:(j+1)*32]),'regrouped targets')
            d=root/(arm+str(j));r=read(d/'report.json');reports[d.name]=sha256_file(d/'report.json')
            require((r['mode'],r['ids'])==(arm,h),'control on a different window')
            if arm=='original':
                require((r['device'],r['receipt'],r['lib'],r['calls'])==
                        ('NVIDIA GeForce RTX 4090',RECEIPT_SHA,LIB,224),'wrong original model')
                v,_=cuda_losses(d,'',r,x)
            else:
                raw=bound(d/'logits.f32',r['logits']);log=bound(d/'stderr',r['stderr']).read_text()
                require((r['gguf'],r['exe'])==({'q6_k':Q6,'q4_k_m':GGUF}[arm],EXE)
                        and 'offloaded 33/33 layers to GPU' in log and 'NVIDIA GeForce RTX 4090' in log
                        and raw.stat().st_size==32*64*32000*4,'wrong GGUF control')
                v=token_losses(np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000)),x[:,1:])
                require((r['windows'],r['nll'],r['ppl'])==(v.mean(1).tolist(),float(v.mean()),float(np.exp(v.mean()))),
                        'conventional control reported different losses')
            rows.append(v)
        losses[arm]=np.concatenate(rows)
    nll={k:float(v.mean()) for k,v in losses.items()}
    return dict(protocol=UPPER_PROTOCOL,family=FAMILY,library=LIB,targets=4096,nll=nll,
                ppl={k:float(np.exp(v)) for k,v in nll.items()},reports=reports,native_max_abs=errors,
                gate=upper_gate(*(losses[k] for k in ('repaired2','old3','old4','repaired3','repaired4'))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();r=audit(a);save(a.out,r);print(r['ppl'],r['gate'],flush=True)
