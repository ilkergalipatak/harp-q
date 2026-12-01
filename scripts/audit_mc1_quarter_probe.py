"""Explain an already-rejected request; never admit a clock or alter a decision."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_mc1_quarter import MAP,NAMES,archive,bit_ids,ledger,read,require,score_events,verify_admission,verify_scope,GPU
from audit_micro_selector import crossed
from harpq.lazy_experts import bound_bytes
from harpq.mc1_quarter_probe import DENSE,PHYSICAL,PREFIX,site_report
from harpq.selector_witness import selected_sites


def audit(root,prior,lang,pin,source,gpu=False):
    baseline=read(prior/'verified.json',PREFIX)
    original=ledger(prior/'receipts.sha256',baseline['ledger'])
    receipts=ledger(root/'receipts.sha256',pin)
    require(set(receipts)=={'probe-source.tgz'}|{f'{tag}/{n}.json' for tag in (DENSE,PHYSICAL) for n in NAMES}
            and receipts['probe-source.tgz']==source)
    bound_bytes(root/'probe-source.tgz',source,1<<20)
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as z:perm=z['p']
    used={v['scope'] for v in baseline['periods'].values()}
    end=max(read(prior/name,h)['end'] for name,h in original.items() if name.endswith('/scope-end.json'))
    sites=selected_sites('quarter-play64',16);observed={};runs={}
    for tag,g in ((DENSE,4),(PHYSICAL,2)):
        def load(study,hashes,n):return read(study/tag/(n+'.json'),hashes[f'{tag}/{n}.json'])
        r,w,a,b=(load(root,receipts,n) for n in NAMES)
        old=load(prior,original,'result');wire=load(prior,original,'stream')
        require(verify_scope(a,b,g,end,used)=='finished' and b['peak']<=g<<30)
        used.add(b['scope']);end=b['end'];verify_admission(GPU,r['idle'])
        require(r['gpu']==GPU and all(r[k]==old[k] for k in ('gpu','map','manifest','probe','mc1'))
                and w['request']==wire['request'] and w['rc']==0 and a['begin']<=w['launch']<w['events'][-1][1]<=end)
        ev=score_events(w['launch'],w['events'],w['request'],'own')
        ref=baseline['periods'][tag]
        require(w['scores']==ev and ev['tokens']==ref['tokens'] and ev['stop']==ref['stop']=='horizon')
        if tag==DENSE:
            require(r['inputs']==old['inputs'] and r['emitted']==old['emitted']==ev['tokens'])
            full=archive(root/tag/'own.npz',r['archive'],19);require(bit_ids(*full)==ref['bits'])
            x,c=archive(root/tag/'issued.npz',r['issued'],19)
            require(bit_ids(x,c)==bit_ids(*archive(prior/tag/'issued.npz',old['issued'],19)))
        else:
            require(all(r[k]==old[k] for k in ('selector','budget','mode','placement','index','kernel','package',
                'host_cap','swap_cap','threads','pool','static_gpu','shared_gpu','gpu_allocator_cap','leaf_queue_kernel'))
                and r['host_admission']['scope']==b['scope'] and 0<r['host_peak']<=b['peak']
                and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap'])
            p,o=(v['panels']['own'] for v in (r,old))
            for u,v in zip([p['prefill'],*p['steps']],[o['prefill'],*o['steps']],strict=True):
                require(u.keys()==v.keys() and all(u[k]==v[k] for k in v if k not in ('ns','guest_read_bytes')))
            x,c=archive(root/tag/'own.npz',p['archive'],19);require(bit_ids(x,c)==ref['bits'])
        require(x[15:].argmax(1).tolist()==ev['tokens'])
        with np.load(BytesIO(bound_bytes(root/tag/'selector.npz',r['quarter_capture'],1<<20)),allow_pickle=False) as z:
            fields=('gate','perm','energy','bands')
            require(set(z.files)=={f't{t}l{i}_{f}' for t,i in sites for f in fields})
            for t,i in sites:
                key=f't{t}l{i}';row=tuple(z[f'{key}_{f}'] for f in fields)
                require(np.array_equal(row[1],perm[i]))
                observed[key,tag]=row,c[t,i]
        runs[tag]=dict(scope=b['scope'],capture=r['quarter_capture'],bit_ids=bit_ids(x,c),tokens=ev['tokens'])
    details={}
    for t,i in sites:
        key=f't{t}l{i}';(d,dp),(p,pp)=(observed[key,tag] for tag in (DENSE,PHYSICAL))
        fact=details[key]=site_report(d,p,dp,pp)
        if gpu:fact['crossed']={k:crossed(row,t,(16,)) for k,row in (('dense_input',d),('physical_input',p))}
    return dict(parent=PREFIX,ledger=pin,source=source,runs=runs,sites=details,admission=False,timed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','prior','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');p.add_argument('source');p.add_argument('--cross-on-gpu',action='store_true')
    a=p.parse_args()
    if a.cross_on_gpu:
        import torch
        from harpq import mixtral_wsl as wsl
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU);idle=wsl.check_idle(GPU);torch.use_deterministic_algorithms(True)
            v=audit(a.root,a.prior,a.lang,a.pin,a.source,True);v.update(replay_gpu=GPU,idle=idle)
    else:v=audit(a.root,a.prior,a.lang,a.pin,a.source)
    print(json.dumps(v,sort_keys=True,allow_nan=False))
