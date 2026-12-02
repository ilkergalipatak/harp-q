"""Matched-window local and external language audit; no weight reads."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_block_patch import audit as screen
from audit_ffn_floor import INPUT,MANIFEST,read,scope
from audit_gate_table_dev import Q4
from audit_live_funded import check
from audit_seven_gains import GATE_Q4,identical
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.block_patch import PAGE,patch_layers
from harpq.channel_bands import LEAF
from harpq.ffn_floor import NAMES,contrast
from harpq.integrity import sha256_file
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED
from harpq.physical_cohort import PROMPT_DEV
from harpq.w4_activation import CATALOG,FIT,distinct_windows


def audit(root,prior,ext,w4,lb,floor,hybrid=False):
    screen_pin='a98988997a3f9de02c0fca1e1da927791d11a75ad1d6f0f11a4cae7310011f6a'
    s=read(root/'patch-screen/result.json',screen_pin)
    check(screen(root/'patch-screen')['advance'],'screen not passed')
    fitpin=sha256_file(root/'patch-fit/result.json');f=read(root/'patch-fit/result.json',fitpin)
    scope(f);check((f['fit'],f['bank'],f['splits'],f['tokens'])==(FIT,PACKED,[24,8],64)
                   and set(f['pages'])=={f'L{i:02d}.patch' for i in range(32)} and
                   all(f['pages'][n]==v for n,v in s['pages'].items()) and
                   all(f['rows'][n]==v for n,v in s['rows'].items()),'changed sentinel or fit')
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-funded-cost.sha256'
    pins={n:h for h,n in (v.split() for v in ledger.read_text().splitlines())}
    dev=array(ext/'model-free/dev.npy',PROMPT_DEV);gate=array(w4/'panel/gate.npy',GATE);cal=array(w4/'panel/fit.npy',FIT)
    for a,b in [(cal,dev),(cal,gate),(dev,gate)]:distinct_windows(a,b)
    qd=read(floor/'q4.json',Q4);qg=read(lb/'gate-q4/result.json',GATE_Q4)
    check(qd['panel']==PROMPT_DEV and qg['inputs']==GATE_INPUT,'external controls')
    result={'beats_both_on_both':True,'panels':{},'planned_optional_bytes':32*(90*LEAF+PAGE)}
    seen={f['scope'],s['scope']}
    if hybrid:
        result['hybrid_layers']=patch_layers(f['rows']);result['hybrid_beats_incumbent_on_both']=True
    for phase,oldphase,ids,ip,q in [('patch-score','ladder',dev,INPUT,np.asarray(qd['rows'])),
                                      ('patch-gate','ladder-gate',gate,GATE_INPUT,evaluate(lb/'gate-q4','q4',qg['output'],gate)[0])]:
        p=root/phase;r=json.loads((p/'result.json').read_text());scope(r)
        check(r['scope'] not in seen and (r['inputs'],r['manifest'],r['fit'],r['maps'],r['refit'],r['patches'])==
              (ip,MANIFEST,CATALOG,MAPS,PACKED,fitpin) and sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()==ip and
              set(r['pins'])=={'wide30','patch30','donor30'},'wrong blind run')
        seen.add(r['scope']);old=read(prior/oldphase/'result.json',pins[oldphase+'/result.json'])
        identical(p,'wide30',r,prior/oldphase,'wide30',old)
        loss={k:evaluate(p,k,h,ids)[0] for k,h in r['pins'].items()}
        for arm in ('donor30','patch30'):
            check(set(r['routes'][arm])==set(NAMES),'missing FFN role')
            for n,tag in r['routes'][arm].items():
                if n.endswith('down_proj'):check(tag==[90,PAGE if arm=='patch30' else 0],'unpaid correction')
                elif n.endswith('up_proj'):check(tag[0]==30 and len(bytes.fromhex(tag[1]))==32,'different allocation')
                else:check(tag=='diag','different gate')
        vals={k:float(np.exp(v[:,16:].mean())) for k,v in {**loss,'external':q}.items()}
        cs={k:contrast(loss['patch30'],v) for k,v in {'donor':loss['donor30'],'incumbent':loss['wide30'],'external':q}.items()}
        result['panels'][phase]=dict(ppl=vals,contrasts=cs)
        result['beats_both_on_both'] &= all(cs[k]['upper95_nll']<0 for k in ('donor','incumbent'))
        if phase=='patch-score':result['passes_external_dev']=cs['external']['upper95_pct']<=1
        if hybrid:
            hp=root/('patch-hybrid' if phase=='patch-score' else 'patch-hybrid-gate')
            h=json.loads((hp/'result.json').read_text());scope(h)
            check(h['scope'] not in seen and set(h['pins'])=={'wide30','patch30','hybrid30'} and
                  all(h[k]==r[k] for k in ('inputs','manifest','fit','maps','refit','patches')) and
                  h['patch_layers']==result['hybrid_layers'],'different hybrid sources or allocation')
            seen.add(h['scope'])
            for k in ('wide30','patch30'):identical(hp,k,h,p,k,r)
            trace=h['routes']['hybrid30'];check(set(trace)==set(NAMES),'missing hybrid projections')
            for n,v in trace.items():
                if int(n.split('.')[2]) not in h['patch_layers']:check(v=='deep-tail','unfunded deep leaves')
                elif n.endswith('down_proj'):check(v==[90,PAGE],'wrong patch funding')
                elif n.endswith('up_proj'):check(v[0]==30 and len(bytes.fromhex(v[1]))==32,'bad route')
                else:check(v=='diag','bad gate')
            hv=evaluate(hp,'hybrid30',h['pins']['hybrid30'],ids)[0]
            hc={k:contrast(hv,v) for k,v in {'incumbent':loss['wide30'],'always_patch':loss['patch30'],'external':q}.items()}
            result['panels'][phase].update(hybrid_ppl=float(np.exp(hv[:,16:].mean())),hybrid_contrasts=hc)
            result['hybrid_beats_incumbent_on_both'] &= hc['incumbent']['upper95_nll']<0
            if phase=='patch-score':result['hybrid_external_dev']=hc['external']['upper95_pct']<=1
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','prior','ext','w4','lb','floor'):p.add_argument(n,type=Path)
    p.add_argument('--out',type=Path);p.add_argument('--hybrid',action='store_true');a=p.parse_args()
    raw=json.dumps(audit(a.root,a.prior,a.ext,a.w4,a.lb,a.floor,a.hybrid),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
