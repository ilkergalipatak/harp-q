"""Physical dynamic/fixed quality and file/H2D accounting. No wall-clock claims."""
import argparse,json,math
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
from audit_micro_teacher import QUALITY_PINS,archive,check_policy,ledger,read,require,row_loss,verify_scope
from audit_micro_wire import GPU,MAP,verify_admission
from audit_mistral_block64 import verified_row
from audit_page_clamp import PRIOR
from harpq.fixed_band_evidence import ranks_from_votes,transitions
from harpq.fixed_band_slot import DYNAMIC,cases
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import input_view,panel


def audit(root,study,lang,reload_pin,retain_pin):
    dynamic=root/'quality-slice-v1';report=read(dynamic/'result.json',DYNAMIC)
    require(report['pilot_fidelity'])
    dp=ledger(dynamic/'receipts.sha256',report['ledger']);old=root/'teacher64-v1'
    prior=ledger(old/'receipts.sha256',PRIOR)
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as m:
        ranks=np.stack([ranks_from_votes(s) for s in m['s']])
    require(ranks.shape==(32,472))
    roots={'wiki':root,'play':root/'second-source-score-v1'}
    ids={k:panel(d/'panels/ids.npy',k) for k,d in roots.items()}
    panels={k:read(d/'quality.json',QUALITY_PINS['wikitext' if k=='wiki' else 'shakespeare'])
            for k,d in roots.items()}
    seen=set();end=0;controls={};overlap={};cells={};deltas={}
    for arm,pin in [('reload',reload_pin),('retain',retain_pin)]:
        base=study/arm;rec=ledger(base/'receipts.sha256',pin)
        work=[(g,k,i,f'g{g}-{arm}{i:03d}-{k}') for g,k,i in cases(arm)]
        require(set(rec)=={t+'/'+n+'.json' for *_,t in work for n in ('scope-start','scope-end','result')})
        for g,k,i,t in work:
            d=base/t
            start,stop=[read(d/(s+'.json'),rec[t+'/'+s+'.json']) for s in ('scope-start','scope-end')]
            require(verify_scope(start,stop,g,end,seen)=='finished' and stop['peak']<=g<<30)
            end=stop['end'];seen.add(stop['scope'])
            r=json.loads(bound_bytes(d/'result.json',rec[t+'/result.json'],2<<20))
            check_policy(r);verify_admission(GPU,r['idle'])
            pt=f'g{g}-physical-{k}';a=read(old/pt/'result.json',prior[pt+'/result.json'])
            x,c,info=verified_row(d,r,a,g,stop,input_view(ids,g,k,i),True,fixed_policy=arm)
            require(np.all(c==ranks[None,:,:]))
            ident=[sha256(v.tobytes()).hexdigest() for v in (x,c)]
            if arm=='reload':controls[k,i]=ident
            info['reload_exact']=controls[k,i]==ident
            b,j=divmod(i,64);dense=read(roots[k]/f'micro-{b}/result.json',panels[k]['pins'][2*b+1])
            fixed=row_loss(x,ids[k][i].tolist());info['fixed_nll']=fixed
            info['delta_dense_fixed']=fixed-dense['windows']['staticmicro'][j]
            src=f'g{g}-slice{i:03d}-{k}'
            rd=json.loads(bound_bytes(dynamic/src/'result.json',dp[src+'/result.json'],2<<20))
            y,p=archive(dynamic/src/'teacher.npz',rd['panels']['teacher']['archive'],64)
            dy=row_loss(y,ids[k][i].tolist());prior_cell=report['periods'][src]
            require(abs(dy-prior_cell['physical_nll'])<1e-12 and prior_cell['file_h2d']==[8872001536,8758231040])
            info.update(dynamic_minus_fixed_nll=dy-fixed,
                        guest_read_bytes=r['panels']['teacher']['prefill']['guest_read_bytes'])
            if arm=='retain':
                deltas.setdefault(f'g{g}/{k}',[]).append(dy-fixed)
                over=transitions(p);pair=f'{k}/{i}'
                if pair in overlap:require(overlap[pair]==over)
                overlap[pair]=over
            cells[t]=info
    total=[sum(v['file_h2d'][j] for v in cells.values()) for j in (0,1)]
    require(len(controls)==len(overlap)==8 and len(seen)==24 and total==[150567124992,147836633088])
    return dict(dynamic=DYNAMIC,ledgers=[reload_pin,retain_pin],periods=cells,total_file_h2d=total,
                adjacent_dynamic_sets=overlap,passed=all(v['reload_exact'] and abs(v['delta_dense_fixed'])<=1e-4
                                                         for v in cells.values()),
                source_caps={k:dict(rows=len(v),dynamic_wins=sum(x<0 for x in v),delta_nll=sum(v)/len(v),
                                    relative_ppl=math.expm1(sum(v)/len(v))) for k,v in deltas.items()},
                online_latency_measured=False,whole_device_vram_measured=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','study','lang'):p.add_argument(key,type=Path)
    p.add_argument('reload_pin');p.add_argument('retain_pin');a=p.parse_args()
    print(json.dumps(audit(**vars(a)),sort_keys=True,allow_nan=False))
