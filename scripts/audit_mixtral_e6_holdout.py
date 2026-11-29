"""Independent CPU audit of sealed coordinates, paired counts, and cluster intervals."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(root, panel, expected_seal='88de50f757e301fc029001e7eeceacb193eea58a2bee87f2a456236ce7a8132a'):
    result=json.loads((root/'result.json').read_bytes())
    seal=json.loads((panel/'seal.json').read_bytes())
    if (digest(panel/'seal.json')!=expected_seal or result['panel']!=expected_seal or digest(panel/'ids.npy')!=seal['ids']
            or len(seal['starts'])!=24):
        raise ValueError('panel identity')
    ids=np.load(panel/'ids.npy',allow_pickle=False)
    report={}; joint={}; paired=None
    idx=np.random.default_rng(620292).integers(24,size=(10000,24))
    for arm in ('trace33','trace32'):
        path=root/(arm+'.json')
        if digest(path)!=result['rows'][arm]: raise ValueError('rows digest')
        records=json.loads(path.read_bytes())
        coords=[(w,p,int(ids[w,p])) for w in range(24) for p in range(6,38)]
        if coords!=[(r['window'],r['pos'],r['token']) for r in records]: raise ValueError('incomplete coordinates')
        pair=[(r['bf0'],r['bf1']) for r in records]
        if paired is not None and paired!=pair: raise ValueError('unpaired teacher')
        paired=pair
        active=np.array([6 in r['q0'] for r in records])
        ref_active=np.array([6 in r['bf0'] for r in records])
        masks=dict(all=np.ones(len(active),bool),q_active=active,both_active=active&ref_active,
                   forced_teacher=active&~ref_active,inactive=~active)
        if any(r['q1']!=r['patched'] for r in records if 6 not in r['q0']):
            raise ValueError('inactive route drift')
        for ordered in (False,True):
            key='ordered' if ordered else 'set'
            eq=(lambda a,b:a==b) if ordered else (lambda a,b:set(a)==set(b))
            good=np.array([eq(r['q1'],r['bf1']) for r in records])
            now=np.array([eq(r['patched'],r['bf1']) for r in records])
            fixed=(~good & now); harmed=good & ~now
            for label,mask in masks.items():
                counts=dict(n=int(mask.sum()),wrong=int((~good&mask).sum()),fixed=int((fixed&mask).sum()),
                            broken=int((harmed&mask).sum()),correct_after=int((now&mask).sum()))
                if counts!=result['results'][arm]['counts'][label][key]: raise ValueError('wrong transitions')
            if not ordered:
                net=(fixed.astype(int)-harmed).reshape(24,32).sum(1)
                joint[arm]=net
                den=(~good).reshape(24,32).sum(1)[idx].sum(1)
                num=fixed.reshape(24,32).sum(1)[idx].sum(1)
                net_ci=np.percentile(net[idx].mean(1)/32,[2.5,97.5]).tolist()
                ok=den>0
                ci=np.percentile(num[ok]/den[ok],[2.5,97.5]).tolist() if ok.any() else None
                if ci is not None: np.testing.assert_allclose(ci,result['results'][arm]['repair_ci'])
                elif result['results'][arm]['repair_ci'] is not None: raise ValueError('undefined fraction')
                np.testing.assert_allclose(net_ci,result['results'][arm]['net_ci'])
                report[arm]=dict(improved_windows=int((net>0).sum()),worsened_windows=int((net<0).sum()),
                                 unchanged_windows=int((net==0).sum()))
    diff=joint['trace32']-joint['trace33']
    report['paired_net_mixed_minus_sustained']=dict(mean=float(diff.mean()/32),
        ci=np.percentile(diff[idx].mean(1)/32,[2.5,97.5]).tolist())
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('panel',type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.panel),sort_keys=True))
