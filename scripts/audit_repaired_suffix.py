"""Independent calibration scores, old/new physical prefix sizes, and real all-prefix GPU replay."""
import argparse
from pathlib import Path
import numpy as np
from audit_compact_budget import bound,read,require
from harpq.group_balance import CAL_SHA
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA,token_losses
from harpq.mistral_spec import PROMPT_IDS
from harpq.suffix_gate import suffix_gate
from harpq.w4_confirmation import CAL_AUDIT,check_native
from score_repaired_suffix import FAMILY
from run_mistral_pilot import save


def generation(root,lib):
    """Re-evaluate the emitted IDs from both raw logit trajectories as well as native budget choices."""
    data=[];scores=[]
    for folder,mode in [('adaptive','stream'),('adaptive-dense','replay')]:
        d=root/folder;r=read(d/'report.json')
        require((r['mode'],r['library'],r['family'],r['prompt'])==(mode,lib,FAMILY,list(PROMPT_IDS)),'wrong adaptive run')
        scores.append(np.load(bound(d/'logits.npy',r['logits']),allow_pickle=False));data.append(r)
    s,v=data;y,z=scores;ids=s['tokens'];n=len(ids)
    require(1<=n<=4 and 2 not in ids[:-1] and (n==4 or ids[-1]==2) and v['tokens']==ids and
            v['stream']==sha256_file(root/'adaptive/report.json') and len(s['steps'])==len(s['io'])==n,
            'different generation length or source')
    for i,(step,io) in enumerate(zip(s['steps'],s['io'],strict=True)):
        quotes=[j*1897922560-(1645752320 if i else 0) for j in range(1,5)]
        prefix=max(p for p in (2,3) if quotes[p-1]<=4<<30)
        require(step==dict(phase='decode' if i else 'prompt',members=[0],columns=1 if i else 4,quotes=quotes,
                    prefix=prefix,charged=quotes[prefix-1],completed=quotes[prefix-1],fallback_projections=0)
                and io['kv']==(4+i)*262144 and io['block_bytes']>=quotes[prefix-1]
                and io['h2d']==(5294946304 if i else 3708235776),'bad adaptive choice or accounting')
    require(y.shape==z.shape==(3+n,32000) and y.dtype==z.dtype==np.float32 and np.isfinite(y).all() and
            np.isfinite(z).all() and np.allclose(y,z,atol=.002,rtol=.002) and np.array_equal(y.argmax(-1),z.argmax(-1))
            and y[3:].argmax(-1).tolist()==ids and float(abs(y-z).max())==v['max_abs'],'raw generation mismatch')
    return dict(tokens=ids,text=s['text'],prefixes=[x['prefix'] for x in s['steps']],max_abs=v['max_abs'],
                source=sha256_file(root/'adaptive/report.json'),replay=sha256_file(root/'adaptive-dense/report.json'))


def audit(a):
    ids=np.load(bound(a.ids,CAL_SHA),allow_pickle=False);labels=ids[:,1:]
    cal=read(bound(a.cal/'final-audit.json',CAL_AUDIT))
    old4=read(bound(a.cal/'balanced/report.json',cal['reports']['balanced']))
    fam=read(bound(a.family/'family.json',FAMILY));lib=sha256_file(a.library)
    manifest=read(bound(a.family/'weights/manifest.json',fam['manifest']))
    require(manifest['packet_count']==47104 and fam['sizes'][1:]==[[n,1897922560] for n in
            ('base.pack','refine-1.pack','refine-2.pack','refine-3.pack')],'wrong aligned suffix costs')
    losses={};spots={};errors={};hashes={}
    for arm in ('old','repaired','native'):
        d=a.root/('prefix-'+arm);f=d/'report.json';r=read(f);hashes[arm]=sha256_file(f)
        require((r['mode'],r['source'],r['family'],r['ids'],r['library'],r['device'])==
                (arm,RECEIPT_SHA,FAMILY,CAL_SHA,lib,'NVIDIA GeForce RTX 4090'),'wrong score source')
        keys=('3','4') if arm=='old' else ('1','2','3','4')
        require(set(r['data'])==set(keys),'missing precision')
        for k in keys:
            p=int(k);s=r['data'][k];f=bound(d/f'p{p}-logits.npy',s['logits']);y=np.load(f,mmap_mode='r',allow_pickle=False)
            require(s['calls']==224,'missing projection')
            if arm=='native':
                expected=dict(requests=11776*p,chunks=11776*p,ssd_physical=1897922560*p,weight_h2d=1854117888*p,
                              gpu_hits=0,ram_hits=0)
                errors[k]=check_native(s,y,spots[k],expected)
                continue
            require(y.shape==(32,64,32000) and y.dtype==np.float32,'wrong dense dimensions')
            v=token_losses(y,labels)
            g=np.load(bound(d/f'p{p}-nll.npy',s['nll']),allow_pickle=False)
            require(g.shape==v.shape and g.dtype==np.float32 and np.allclose(g,v,rtol=2e-5,atol=2e-5),'wrong GPU loss')
            losses[arm+k]=v
            if arm=='repaired':
                spots[k]=y[:1,:5].copy()
                if p==2:require(s['logits']==old4['logits'],'merged prefix altered training W4 logits')
    nll={k:float(v.mean()) for k,v in losses.items()}
    return dict(family=FAMILY,ids=CAL_SHA,library=lib,adaptive=generation(a.root,lib),reports=hashes,
                gate=suffix_gate(*(losses[k] for k in ('repaired2','old3','old4','repaired3','repaired4'))),
                nll=nll,ppl={k:float(np.exp(v)) for k,v in nll.items()},native_errors=errors)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','family','cal','ids','library','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=audit(a);save(a.out,result);print(result['ppl'],result['gate'],flush=True)
