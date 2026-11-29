"""Independently verify matched rank-one errors, frozen vectors, traffic and promotion rule."""
import argparse,json,math
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_k_fill import (verify_ids,bounded,npfile,need,FIRST,SECOND,THIRD,FOURTH,SEAL as FIFTH,
                          POLICY,MANIFEST,MAPPING,CERT,GPU,verify_admission,sha256_file,compare)
from harpq.k_rank import decode_pair,role_gain
from harpq.lazy_experts import bound_bytes

SEAL='b5644d7b32a43e79dd5d1370920d489a3b8d3a1fc27cb8a6c4addb7d2d485061'


def audit(a):
    seal=bounded(a.root/'panels/seal.json',SEAL);verify_ids(a,seal,(FIRST,SECOND,THIRD,FOURTH,FIFTH),(620331,620332))
    drop=bounded(a.policy,POLICY)['omit'];m=bounded(a.manifest,MANIFEST)['index'];out=a.root/'out'
    names=[f'blk.{i}.{role}.weight' for i in range(32) for role in MAPPING]
    def ledger(n,d):
        v=m[n];r,c=v['shape'];widths={'Q4_K':[80,64],'Q6_K':[82,64,64]}[v['kind']][:d]
        bodies=[r*c//256*s for s in widths];sizes=[4096+4096*((s+4095)//4096) for s in bodies]
        need(sizes==v['size'][:d],'projection manifest');return [n,d,sum(sizes),sum(bodies)]
    f=out/'fit/run';fitpath=f/'fit.json';fitsha=sha256_file(fitpath);fits=json.loads(fitpath.read_bytes())['coeff']
    need(sorted(fits)==drop,'wrong fitted projections');side=[]
    for n in drop:
        r,c=m[n]['shape'];blob=bound_bytes(f/(n+'.krank'),fits[n],65536)
        u,v=decode_pair(blob,n,m[n]['sha'][1],r,c)
        need(abs(np.linalg.norm(u.astype('f8'))-1)<.001,'direction is not normalized')
        side.append([n,len(blob),u.nbytes+v.nbytes])
    vals={};raw={};hashes={};windows={};spectra={};single={}
    for arm in (('fit','half','probe','full','base','learned') if a.language else ('fit','half','probe')):
        path=out/arm/'run';report=path/(arm+'.json');v=json.loads(report.read_bytes());hashes[arm]=sha256_file(report)
        train=arm=='fit';measured=arm in ('probe','learned');split='fit' if train else 'screen'
        verify_admission(GPU,v['idle']);count=32 if train else 64
        need([v[n] for n in ('tag','gpu','seal','policy','manifest','cert','panel','fit')]==
             [arm,GPU,SEAL,POLICY,MANIFEST,CERT,seal[split]['file'],fitsha if measured else None],'run identity')
        bill=[]
        for n in names:
            d=len(m[n]['sha']) if n not in drop or arm=='full' else 2
            bill.append(ledger(n,d))
            if n in drop and arm in ('fit','probe'):bill.append(ledger(n,3))
        need(v['traffic']==bill and v['aux']==[ledger('token_embd.weight',2),ledger('output.weight',3)],'incorrect JIT')
        need(v['coeff']==(fits if train or measured else {}) and sorted(v['side'])==(sorted(side) if measured else []),
             'missing factor file or wrong transfer')
        mat=npfile(path/'loss.npy',v['loss']);raw[arm]=v['loss']
        need(mat.shape==(count,64) and mat.dtype==np.float64 and np.isfinite(mat).all() and
             np.allclose(mat.mean(1),v['windows'],atol=1e-11,rtol=0),'bad losses')
        vals[arm]=mat.mean(1)
        need(sorted(v['details'])==(drop if arm in ('fit','probe') else []),'wrong diagnostics')
        for n,digest in v['details'].items():
            with np.load(BytesIO(bound_bytes(path/(n+'.npz'),digest,131072)),allow_pickle=False) as z:
                b=z['before'];c=z['after'];s=z['spectrum']
                need(b.shape==c.shape==(count,) and s.shape==(min(count*64,m[n]['shape'][0]),)
                     and np.isfinite(s).all() and np.all(s[:-1]>=s[1:]) and min(s)>=0 and
                     np.all(b>0) and np.all(c>=0) and np.allclose(z['formula'],c,rtol=1e-6,atol=1e-10)
                     and abs(s.sum()/b.sum()-1)<1e-8,'inconsistent output spectrum')
                gain=1-c.sum()/b.sum();ceiling=s[0]/s.sum()
                need(gain<=ceiling+1e-6 and (not train or abs(ceiling-gain)<1e-5),'fit or oracle inconsistency')
                if not train:
                    windows[n]=(b,c);single[n]=float(gain)
                    spectra[n]=[float(s[:k].sum()/s.sum()) for k in (1,4,16,64)]
    need(raw['probe']==raw['half'],'oracle influenced the model trajectory')
    free=[sum(ledger(n,3)[j]-ledger(n,2)[j] for n in drop) for j in (2,3)]
    packed=[sum(v[j] for v in side) for j in (1,2)]
    manifest_bytes=fitpath.stat().st_size
    extra=[packed[0]+4096*((manifest_bytes+4095)//4096),packed[1]]
    affordable=all(200*d<=budget for d,budget in zip(extra,free));roles={};limits={}
    for role in ('attn_v','ffn_down'):
        keys=[n for n in drop if n.split('.')[2]==role]
        before,after=zip(*(windows[n] for n in keys));roles[role]=role_gain(before,after)
        limits[role]=np.median([spectra[n] for n in keys],axis=0).tolist()
    advance=affordable and all(g['median']>=.05 and g['lower']>0 for g in roles.values())
    result=dict(seal=SEAL,fit=fitsha,roles=roles,advance=advance,ceiling_medians=limits,per_matrix=single,
                side=packed,metadata=manifest_bytes,charged=extra,avoided=free,half_loss=raw['half'],
                receipts=hashes,performance='not measured')
    if a.language:
        need(advance,'scoring a failed candidate');cmp={k:compare(vals['learned'],vals[k]) for k in ('base','half','full')}
        result.update(comparisons=cmp,confirm=cmp['full']['upper']<=math.log1p(.01) and
                      all(cmp[k]['upper']<0 for k in ('base','half')),
                      ppl={k:math.exp(vals[k].mean()) for k in ('full','base','half','learned')})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','policy','manifest'):p.add_argument(k,type=Path)
    p.add_argument('prior',nargs=5,type=Path);p.add_argument('--language',action='store_true')
    print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
