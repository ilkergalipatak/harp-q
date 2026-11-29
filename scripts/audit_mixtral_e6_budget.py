"""Audit an equal-VRAM E6 run against archived packet extents, logits and route rows."""
import argparse
from collections import Counter
import json
from pathlib import Path

from audit_mixtral_e6_residual import ARMS, PINS, check
from harpq.checkpoint_block import ATTN, expert_names
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_e6_budget import SLOT, donor, placement, memory_delta
from harpq.mixtral_e6_residual import trace_lanes

REFERENCE='598a73479edb6bb93d6cc5c4e8eb9222cc2217bf6e79fd8d4728ca8a25f3e414'
ARCHIVE_AUDIT='3813521d9ea7483ca786279efa392a940fd3e938bc9ecd01628dcb2d64d1a825'
MODES=('base','fixed','swap')


def identity(a):
    r=json.loads((a.run/'result.json').read_bytes())
    ref=json.loads(bound_bytes(a.reference/'run1/result.json',REFERENCE,65536))
    check(r['e6_reference']==REFERENCE and all(r[k]==ref[k] for k in ('panel','prior','gpu','library','pins')),
          'archive binding changed')
    s=r['plan']['donor']
    check(s==donor(r['plan']['combined']) and r['plan']['combined']==
          list(map(sum,zip(*(r['plan']['calibration_visits'][arm] for arm in ARMS),strict=True))),
          'wrong donor')
    for arm in ARMS:
        for mode in MODES:
            target=ref['arms'][arm]['base' if mode=='base' else 'fixed']; case=r['arms'][arm][mode]
            check(sha256_file(a.run/f'{arm}-{mode}.json')==case['rows'] and
                  all(case[k]==target[k] for k in ('rows','scores','inputs','logits')), 'changed route evidence')
            mem=case['memory']
            check({k:g['gpu_reserved'] for k,g in mem['groups'].items()}==
                  {k:n*SLOT for k,n in placement(s,mode=='swap').items()} and
                  mem['pool']==5120*SLOT and mem['samples']==792,'bad native reservation evidence')
            check(mem['streaming']==10*SLOT==sum(g['gpu_slot'] for g in mem['groups'].values()) and
                  mem['workspace']==sum(g['device_workspace'] for g in mem['groups'].values()) and
                  0<mem['torch_peak_allocated']<=mem['torch_peak_reserved'] and
                  0<mem['cuda_start_used']<=mem['cuda_peak_sampled'],'bad memory counters')
    return r


def traffic(a,r):
    from audit_mixtral_traffic import inventory
    prior=json.loads(bound_bytes(a.reference/'audit.json',ARCHIVE_AUDIT,65536))['traffic']
    old_trace=a.reference/'run1.stderr'
    check(sha256_file(old_trace)==prior['trace_sha256'],'wrong prior trace')
    pins=json.loads(bound_bytes(a.packs/'pins.json',PINS,65536))
    inverse={}; sizes={}
    for layer,root in enumerate((a.base_package,a.packs/'1')):
        receipt=json.loads(bound_bytes(root/'receipt.json',pins[layer]['receipt'],65536))
        _,packets=inventory(root,receipt)
        for (n,s,c),extent in packets.items():
            check(extent not in inverse,'ambiguous extent')
            key=(layer,n,s,c); inverse[extent]=key; sizes[key]=extent[-1]
    def lanes(path,modes):
        with path.open() as f:
            return trace_lanes(f,inverse,[(arm,m) for arm in ARMS for m in modes])
    old=lanes(old_trace,('base','fixed','fit')); new=lanes(a.trace,MODES)
    out={}; source=r['plan']['donor']
    for arm in ARMS:
        cases=out[arm]={}
        for mode in MODES:
            reads=new[arm,mode]; case=r['arms'][arm][mode]
            if mode!='swap': check(reads==old[arm,mode],'archived control traffic did not replicate')
            else:
                fit=old[arm,'fit']
                check(reads.keys()==fit.keys(),'unexpected packet or incomplete coverage')
                for key,times in reads.items():
                    l,n,s,c=key
                    if l or n not in expert_names(source):
                        check(times==fit[key],'non-donor traffic differs from expanded cache')
                    else: check(times>=fit[key],'missing compulsory donor read')
            owners=Counter(); groups=Counter(); donor_stages=Counter()
            for (l,n,s,c),times in reads.items():
                physical=times*sizes[l,n,s,c]
                owners['attention'+str(l) if n in ATTN else 'experts0']+=physical
                name=f'att{l}' if n in ATTN else ('donor' if n in expert_names(source) else
                     'e6' if n in expert_names(6) else 'other')
                groups[name]+=physical
                if name=='donor': donor_stages[s]+=physical
            check(owners=={k:c['ssd_physical'] for k,c in case['counts'].items()},'runtime/IO trace mismatch')
            cases[mode]=dict(total=sum(groups.values()),groups=dict(groups),donor_stages=dict(donor_stages))
        swap=cases['swap']
        for mode in ('base','fixed'):
            cases['swap']['minus_'+mode]=swap['total']-cases[mode]['total']
        cases['swap']['minus_fit']=swap['total']-prior['arms'][arm]['fit']['total']
        check(cases['swap']['minus_fit']==swap['groups']['donor']-cases['base']['groups']['donor'],
              'increment over expanded cache not explained by donor alone')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('run','reference','trace','packs','base-package'):
        p.add_argument('--'+n,type=Path,required=n in ('run','reference'))
    a=p.parse_args(); r=identity(a)
    out=dict(run=sha256_file(a.run/'result.json'),plan=r['plan'],arms={})
    for arm,results in r['arms'].items():
        out['arms'][arm]=dict(scores=results['swap']['scores'],memory={m:dict(
            (k,v) for k,v in case['memory'].items() if k!='groups') for m,case in results.items()})
        out['arms'][arm]['memory_delta']={m:memory_delta(results['swap']['memory'],results[m]['memory'])
                                         for m in ('base','fixed')}
    if a.trace:
        check(a.packs and a.base_package,'missing package roots')
        out.update(traffic=traffic(a,r),trace_sha256=sha256_file(a.trace))
    print(json.dumps(out,sort_keys=True,separators=(',',':'),allow_nan=False))
