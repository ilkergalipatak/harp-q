"""Portable replay of the label-free calibration and independent vocabulary probe."""
import argparse
import json
from pathlib import Path
import re
import numpy as np
from audit_ffn_floor import load,scope
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.unpaid_distill import GRID,fit_choice,gate,paired_nll
from harpq.v4_language_map import FIRST,LAST

INVENTORY='214c1c04177019a436740502234557a2e5ccf58e6bd28f8a35921290aeb850b4'
GG='5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32'


def inspect(folder,stage,arms,raw):
    r=json.loads((folder/'result.json').read_text());scope(r)
    if (r['stage']!=stage or r['inputs']!={'fit':FIRST,'hold':LAST}[stage] or r['parts'] or
            r['gguf']!=GG or r['inventory']!=INVENTORY or set(r['loss'])!=set(arms) or
            set(r['factors'])!={f'L{i:02d}.fac' for i in range(32)} or set(r['price'])!={str(i) for i in range(32)}):
        raise ValueError('wrong study or sources')
    probe=load(folder/'probe.npz',r['probe'],6<<20)
    if set(probe)!={'teacher',*arms}:raise ValueError('incomplete vocabulary probe')
    def logp(y):
        if y.shape!=(32000,) or y.dtype!=np.float32 or not np.isfinite(y).all():raise ValueError('bad scores')
        z=y.astype('f8')-float(y.max());return z-np.log(np.exp(z).sum())
    t=logp(probe['teacher']);loss={}
    for k,arr in r['loss'].items():
        z=np.asarray(arr,'f8');kl=np.sum(np.exp(t)*(t-logp(probe[k])))
        if z.shape!=(16,64) or not np.isfinite(z).all() or z.min()<0 or abs(kl-z[0,16])>1e-11:
            raise ValueError('bad KL or independent normalizer')
        loss[k]=z[:,16:].mean(1)
    for i in range(32):
        f=f'L{i:02d}.fac';a,b,c,h=r['price'][str(i)]
        if ((a,b,c)!=(299840,112*37*4096,3116) or not re.fullmatch('[a-f0-9]{64}',h) or
                not re.fullmatch('[a-f0-9]{64}',r['factors'][f])):raise ValueError('wrong price or digest')
        if raw and stage=='fit':
            if (folder/f).stat().st_size!=a or sha256_file(folder/f)!=r['factors'][f]:raise ValueError('mutated factors')
    return r,loss


def audit(fit,hold,raw=False):
    f,train=inspect(fit,'fit',('zero',*GRID),raw)
    h,held=inspect(hold,'hold',('zero','local','frozen'),False)
    pin=sha256_file(fit/'result.json');k=fit_choice({k:train[k] for k in GRID})
    if (f['scope']==h['scope'] or h['fit_source']!=pin or f['fit_source'] is not None or
            k!=h['choice'] or k!=f['choice'] or f['proof']!=h['proof'] or len(f['proof'])!=224 or
            f['factors']!=h['factors']):raise ValueError('wrong frozen configuration')
    return dict(fit_receipt=pin,held_receipt=sha256_file(hold/'result.json'),choice=k,gains=GRID[k],
                train_kl={key:float(train[kk].mean()) for key,kk in [('zero','zero'),('local','local'),('frozen',k)]},
                held_kl={k:float(z.mean()) for k,z in held.items()},decision=gate(held['zero'],held['local'],held['frozen']),
                histories_per_split=16,scored_per_split=768,real_parent_frames=3584,record_bytes=32*299840,
                max_added_per_frame=3116,prior_slack=3944,extra_parent_pages=0)


def suffix_replay(hold,replay,path):
    h,_=inspect(hold,'hold',('zero','local','frozen'),False)
    r=json.loads((replay/'result.json').read_text());scope(r)
    if (r['stage']!='suffix' or r['scope']==h['scope'] or set(r['parts'])!={'visible'} or
            any(r[k]!=h[k] for k in ('loss','inputs','fit_source','choice','inventory','gguf','price','factors','probe','proof'))):
        raise ValueError('a frozen prediction, path or control changed')
    ids=np.frombuffer(bound_bytes(path,LAST,8192),'<i8').reshape(16,64)[:,17:]
    p=load(replay/'probe.npz',r['probe'],6<<20);a=load(replay/'visible.npz',r['parts']['visible'],1<<20)
    keys=('teacher','zero','local','frozen');loss={};top={}
    if set(a)!={k+'_'+s for k in keys for s in ('lz','top','chosen')}:raise ValueError('invalid suffix payload')
    for k in keys:
        z,c,t=(a[k+'_'+s] for s in ('lz','chosen','top'))
        y=p[k].astype('f8');m=y.max();norm=m+np.log(np.exp(y-m).sum())
        if (any(v.shape!=(16,47) for v in (z,c,t)) or z.dtype!='f8' or c.dtype!='f4' or t.dtype!='i4'
                or not np.isfinite(z-c).all() or (z-c).min()<0 or t.min()<0 or t.max()>=32000
                or c[0,0]!=y[ids[0,0]] or t[0,0]!=y.argmax() or abs(norm-z[0,0])>1e-10):
            raise ValueError('invalid true-target loss')
        loss[k]=z-c;top[k]=int((t==ids).sum())
    return dict(receipt=sha256_file(replay/'result.json'),all_held_kl_reproduced=True,
                ppl={k:float(np.exp(v.mean())) for k,v in loss.items()},top1_correct=top,
                frozen_vs_zero=paired_nll(loss['frozen'],loss['zero']),frozen_vs_local=paired_nll(loss['frozen'],loss['local']),
                local_vs_zero=paired_nll(loss['local'],loss['zero']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('fit','hold','out'):p.add_argument(n,type=Path)
    p.add_argument('--raw',action='store_true');p.add_argument('--suffix',type=Path);p.add_argument('--ids',type=Path)
    a=p.parse_args();v=audit(a.fit,a.hold,a.raw)
    if a.suffix:v['exploratory_visible']=suffix_replay(a.hold,a.suffix,a.ids)
    with a.out.open('x') as f:json.dump(v,f,sort_keys=True,allow_nan=False,indent=2);f.write('\n')
