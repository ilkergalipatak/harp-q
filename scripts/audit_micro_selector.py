"""Reproduce frozen-site diagnostics, binding each observed forward to its uninstrumented archive."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import archive, ledger, read, require, verify_scope
from audit_micro_wire import check_policy, verify_admission, GPU, MAP, MANIFEST, FIT
from harpq.lazy_experts import bound_bytes
from harpq.qlayer import micro_choices
from harpq.selector_witness import contrast, describe, selected_sites

PRIOR={'prefix':('teacher64-prefix-v1','d151f3b33fdaf1941a9e22eb86bb7f637d22bcca2f8e2feb4ac9e5113583f9ea'),
       'full':('teacher64-v1','7efd2f866b87e9a2e893cc126bfd91e69736b67d2e79b2ee98117b9c9279afee')}


def crossed(row,t,widths=(16,64)):
    # Recreate both production expressions. Reductions are per band, never across tokens;
    # fill the other rows with identical input to give the dense reduction its original shape.
    import torch
    gate,perm,energy,bands=row
    x=torch.from_numpy(gate).cuda();p=torch.from_numpy(perm.astype('i8')).cuda()
    def stats(e,b):
        return dict(energy_exact=bool(np.array_equal(e,energy)),ranked_equal=bool(np.array_equal(b,bands)),
                    set_equal=bool(np.array_equal(np.sort(b),np.sort(bands))),
                    max_energy_delta=float(np.abs(e-energy).max()))
    es=x.double().square().index_select(-1,p).reshape(448,32).sum(-1)
    out={'physical':stats(es.cpu().numpy(),es.argsort(descending=True,stable=True)[:59].cpu().numpy())}
    for n in widths:
        w=x.repeat(n,1)
        ev=w.index_select(-1,p).double().square().reshape(n,448,32).sum(-1).cpu().numpy()
        choices,_=micro_choices(ev);j=t%n
        out[f'dense{n}']=stats(ev[j],choices[j])
    return out


def audit(parent,prefix_pin,full_pin,use_prior_scores=False,gpu=False):
    summary={};by_site={};seen=set();prev=0;receipts={}
    for label,pin in [('prefix',prefix_pin),('full',full_pin)]:
        root=parent/('selector-'+label+'-v1');refname,refpin=PRIOR[label];ref=parent/refname
        pins=ledger(root/'receipts.sha256',pin);original=ledger(ref/'receipts.sha256',refpin)
        tags=['g4-oracle-wiki','g4-oracle-play']
        if label=='full':tags+=['g2-physical-wiki','g2-physical-play']
        require(set(pins)=={f'{tag}/{name}.json' for tag in tags for name in ('scope-start','scope-end','result')})
        n=16 if label=='prefix' else 64
        for tag in tags:
            gib,role,key=tag.split('-');gib=int(gib[1:]);d=root/tag
            a,b,r=[read(d/(k+'.json'),pins[f'{tag}/{k}.json']) for k in ('scope-start','scope-end','result')]
            old=read(ref/tag/'result.json',original[tag+'/result.json'])
            require(verify_scope(a,b,gib,prev,seen)=='finished' and b['peak']<=gib<<30)
            seen.add(b['scope']);prev=b['end'];verify_admission(GPU,r['idle'])
            require((r['gpu'],r['map'],r['manifest'],r['probe'])==(GPU,MAP,MANIFEST,FIT))
            def score_id(v):return v['archive'] if role=='oracle' else v['panels']['teacher']['archive']
            require(score_id(r)==score_id(old))
            if role=='oracle':require(r['inputs']==old['inputs'])
            else:
                check_policy(r)
                require(r['host_admission']['scope']==b['scope'] and
                        all(r[k]==old[k] for k in ('package','kernel','leaf_queue_kernel','host_cap','swap_cap')))
            path=ref/tag if use_prior_scores else d
            _,choices=archive(path/'teacher.npz',score_id(r),n)
            who='physical' if role=='physical' else f'dense{n}'
            receipts[key+'-'+who]=dict(archive=score_id(r),selector=r['selector'],scope=b['scope'])
            sites=selected_sites(key,n);fields=('gate','perm','energy','bands')
            with np.load(BytesIO(bound_bytes(d/'selector.npz',r['selector'],1<<20)),allow_pickle=False) as z:
                require(set(z.files)=={f't{t}l{i}_{f}' for t,i in sites for f in fields})
                for t,i in sites:
                    site=f'{key}:t{t}l{i}';row=tuple(z[f't{t}l{i}_{f}'] for f in fields)
                    fact=describe(*row,choices[t,i]);by_site.setdefault(site,{})[who]=row
                    if gpu:fact['crossed']=crossed(row,t)
                    summary.setdefault(site,{'paths':{}})['paths'][who]=fact
    for site,inputs in by_site.items():
        summary[site]['comparisons']={a+'_vs_'+b:contrast(inputs[a],inputs[b]) for a,b in
            [('dense64','physical'),('dense16','physical'),('dense16','dense64')] if a in inputs and b in inputs}
    return dict(prefix=prefix_pin,full=full_pin,receipts=receipts,sites=summary)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('parent',type=Path)
    p.add_argument('prefix_pin');p.add_argument('full_pin')
    p.add_argument('--use-prior-scores',action='store_true',help='reuse the SHA-identical, previously verified score files')
    p.add_argument('--cross-on-gpu',action='store_true');a=p.parse_args()
    if a.cross_on_gpu:
        import torch
        from harpq import mixtral_wsl as wsl
        with wsl.gpu_lock(GPU):
            idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU);torch.use_deterministic_algorithms(True)
            result=audit(a.parent,a.prefix_pin,a.full_pin,a.use_prior_scores,True)
            result['replay_gpu']=GPU;result['idle']=idle
    else:result=audit(a.parent,a.prefix_pin,a.full_pin,a.use_prior_scores)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
