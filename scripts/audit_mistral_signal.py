"""Score stored causal histories with NumPy, recompute the pre-decision feature and the gate."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.integrity import sha256_file
from harpq.mistral_signal import ARMS,WARM,fit_rule,assess
from harpq.mistral_quality import RECEIPT_SHA,token_losses

PROTOCOL='9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d'


def read(p):return json.loads(p.read_text())


def array(d,k,h):
    f=d/(k+'.npy')
    if sha256_file(f)!=h:raise ValueError('changed evidence: '+str(f))
    return np.load(f,mmap_mode='r',allow_pickle=False)


def audit(root,phase):
    temporal=phase=='temporal';split='fit' if temporal else phase
    proto=root/'inputs/protocol.json'
    if sha256_file(proto)!=PROTOCOL:raise ValueError('wrong frozen protocol')
    if phase!='fit':
        fit=read(root/'fit.json')
        if fit!=audit(root,'fit'):raise ValueError('changed trained decision')
    if phase=='confirm':
        g=read(root/'gate.json')
        if g['decision']['passed'] is not True or g!=audit(root,'gate'):raise ValueError('confirmation withheld')
    ids=array(root/'inputs',split,read(proto)['phases'][split]['sha256'])
    d=root/phase;sg=read(d/'signal.json')
    h=array(d,'warm_hidden',sg['warm_hidden']);ts=array(d,'token_signal',sg['token_signal'])
    if h.shape!=(32,8,4096) or h.dtype!=np.float32 or ts.shape!=(32,8) or ts.dtype!=np.float64:
        raise ValueError('wrong activation coverage')
    z=h.astype('f8');feature=np.max(np.abs(z),axis=-1)/np.sqrt(np.mean(z*z,axis=-1))
    if not np.isfinite(feature).all() or not np.allclose(feature,ts,rtol=1e-12,atol=1e-12):
        raise ValueError('CPU/GPU signal mismatch')
    f=feature.mean(axis=1)
    result=dict(protocol=PROTOCOL,phase=phase,feature=f.tolist(),signal_sha256=sha256_file(d/'signal.json'),rows={})
    losses={}
    keys=(['w4']+[f'{t}_{k}' for t in ('prompt','all') for k in ('attn','mlp','head')]
          if temporal else ARMS if phase=='fit' else ARMS[:4])
    for k in keys:
        arm=d/k;r=read(arm/'report.json')
        if (r['phase'],r['arm'],r['protocol'],r['receipt'],r['calls'])!=(phase,k,PROTOCOL,RECEIPT_SHA,224):
            raise ValueError('wrong scored condition')
        y=array(arm,'logits',r['logits']);nll=array(arm,'nll',r['nll'])
        if y.shape!=(32,128,32000) or nll.shape!=(32,128):raise ValueError('wrong score shape')
        loss=token_losses(y,ids[:,1:])
        if not np.allclose(nll,loss,rtol=2e-5,atol=2e-5):raise ValueError('CPU/GPU loss mismatch')
        if k=='w4':warm=y[:,:WARM].copy()
        elif not temporal and not np.allclose(y[:,:WARM],warm,rtol=.002,atol=.002):
            raise ValueError('lookahead changed warm logits')
        if temporal:
            if k=='w4':
                ref=np.load(root/'fit/w4/logits.npy',mmap_mode='r',allow_pickle=False)
                if not all(np.allclose(a,b,rtol=.002,atol=.002) for a,b in zip(ref,y,strict=True)):
                    raise ValueError('repeated W4 logits changed')
            elif k.startswith('all_'):
                ref=np.load(d/k.replace('all_','prompt_')/'logits.npy',mmap_mode='r',allow_pickle=False)
                if not np.allclose(y[:,:WARM],ref[:,:WARM],rtol=.002,atol=.002):
                    raise ValueError('future precision leaked into prompt')
        v=loss[:,WARM:].mean(axis=1);losses[k]=v
        result['rows'][k]=dict(window_nll=v.tolist(),mean_nll=float(v.mean()),ppl=float(np.exp(v.mean())),
             correct=int((y[:,WARM:].argmax(-1)==ids[:,WARM+1:]).sum()),targets=32*(128-WARM),
             source_sha256=sha256_file(arm/'report.json'))
    if temporal:
        if not np.allclose(losses['w4'],fit['rows']['w4']['window_nll'],rtol=2e-5,atol=2e-5):
            raise ValueError('repeated W4 losses changed')
        result['fit_sha256']=sha256_file(root/'fit.json')
        result['effects']={}
        for k in ('attn','mlp','head'):
            b=losses['w4'];p=losses['prompt_'+k];s=np.asarray(fit['rows'][k]['window_nll']);a=losses['all_'+k]
            result['effects'][k]={n:float(x.mean()) for n,x in
                                  dict(prompt=p-b,suffix=s-b,whole=a-b,interaction=a-p-s+b).items()}
        return result
    if phase=='fit':
        result['rule']=fit_rule(f,losses['mid'],losses['stride'])
        result['fixture_cut']=float(np.median(f))
        b,a,m,am=(losses[k] for k in ('w4','attn','mlp','head'))
        result['early_nll_delta']={k:float(v.mean()) for k,v in
            dict(attn=a-b,mlp=m-b,both=am-b,interaction=am-a-m+b).items()}
    else:
        result['fit_sha256']=sha256_file(root/'fit.json')
        if phase=='confirm':result['gate_sha256']=sha256_file(root/'gate.json')
        result['rule']=fit['rule']
    result['decision']=assess(result['rule'],f,losses['mid'],losses['stride'],losses['w4'])
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=('fit','gate','confirm','temporal'))
    p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();r=audit(a.root,a.phase)
    with a.output.open('x') as out:json.dump(r,out,sort_keys=True,allow_nan=False)
    if a.phase=='temporal':print(r['phase'],r['effects'],flush=True)
    else:print(r['phase'],r['rule'],r['decision']['counts'],'passed:',r['decision']['passed'],flush=True)
