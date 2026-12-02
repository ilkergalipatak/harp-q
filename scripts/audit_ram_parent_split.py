"""Portable paired replay of live RAM dot, numerical output and packet selection."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_rank_budget import reprice, validate_arrays, read, arrays, MANIFEST, admission_limits
from audit_external_history import board
from harpq.external_history import clock
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import PROMPT_DEV
from harpq.fallback_history import depth
from harpq.ram_parents import HOST_LIB, eligible, operand_bill, ram_only_floor, parent_floor, reconcile

EXTERNAL='e32f04d932a02f4b417cb9117d5943eae029e49e9e3c4a0f37c69e9fbbf9a797'
ORDER=('r0-4C','r0-4H','r0-2H','r0-2C','r32-2C','r32-2H','r32-4H','r32-4C')


def compare(actual,ref,ids):
    diff=abs(actual['logits'][16:].astype('f8')-ref['logits'][16:])
    base=ref['logits'][16:]
    result=dict(max_abs=float(diff.max()),outside=int((diff>.002+.002*abs(base)).sum()),
                argmax_changes=int((base.argmax(1)!=actual['logits'][16:].argmax(1)).sum()))
    for k in ('up','down'):
        x,y=actual[k][16:],ref[k][16:]
        result[k]=dict(order_changed=int(np.any(x!=y,-1).sum()),
                       sets_changed=int(np.any(np.sort(x,-1)!=np.sort(y,-1),-1).sum()),total=x.shape[0]*x.shape[1])
    def loss(z):return float(token_losses(z['logits'][None],ids[None,1:])[0,16:].mean())
    result['nll']=loss(actual);result['vs_h_ppl_pct']=100*float(np.expm1(result['nll']-loss(ref)))
    return result


def audit(root,ext):
    old=read(ext/'result.json',EXTERNAL); meta=ext/'model-free'
    index=read(meta/'manifest.json',MANIFEST)['matrices']
    panel=meta/'dev.npy'
    if sha256_file(panel)!=PROMPT_DEV:raise ValueError('wrong development panel')
    ids=np.load(panel,allow_pickle=False); cells={};scopes=set(); last=None
    for key in ORDER:
        row=int(key.split('-')[0][1:]); g=int(key[-2]); hybrid=key[-1]=='C'; refkey=key[:-1]+'H'
        f=root/key/'dev-learned'; donor=ext/refkey/'dev-learned'; rec=old['cells'][refkey]
        ref=read(donor/'result.json',rec['receipt'],16<<20); raw_ref=arrays(donor,ref)
        pin=sha256_file(f/'result.json'); r=read(f/'result.json',pin,16<<20); raw=arrays(f,r)
        validate_arrays(raw,raw_ref,64,16 if hybrid else 64,False)
        start,end,board_peak=board(root/key/'board.csv')
        if ((last and start<=last) or r['scope'] in scopes or not r['scope'].startswith('run-') or
                r['arm']!='dev-learned' or r['inputs']!=ids[row,:64].tolist() or
                r['predictions']!=raw['logits'].argmax(1).tolist()):raise ValueError('wrong run or history')
        scopes.add(r['scope']);last=end
        if hybrid:
            admitted={n:size for n,(tier,_,size) in r['slots'].items() if eligible(n,tier,depth(n))}
            v=r['host_admission']
            if r['host_lib']!=HOST_LIB or set(v)!=set(admitted):raise ValueError('wrong host admissions')
            for n,(size,repack,rel,scaled,diagnostic) in v.items():
                if (size!=admitted[n] or repack<=0 or not 0<=rel<=1e-5 or not 0<=scaled<=2e-4 or
                        diagnostic!=sum(operand_bill(*index[n]['shape']))):raise ValueError('bad local dot')
        else:
            if 'host_admission' in r or 'host_lib' in r:raise ValueError('contaminated control')
            admitted={};v={}
        bills=[];steps=[];dot=[];copy=[]
        for s in r['steps']:
            if not hybrid and 'host_dot' in s:raise ValueError('control executed a host dot')
            norm,sv,dx,uy=reconcile(dict(s,host_dot=s.get('host_dot',[])),index,admitted)
            steps.append(dict(s,base=norm))
            if s['start']:
                bills.append((sv,dx,uy))
                dot.append(sum(z[-1] for z in s.get('host_dot',[]))/1e6)
                copy.append(sum(z[-2] for z in s.get('host_dot',[]))/1e6)
        if len(bills)!=48 or len(set(bills))!=1:raise ValueError('unstable per-token operand bill')
        # Only after checking every local receipt, restore its nominal GPU charge
        # for the independent existing auditor of tiers, maps, reads, tickets and bills.
        priced=reprice(dict(r,steps=steps),raw,ref,index,g,True,False)
        saved,dx,uy=bills[0]; file,nominal=priced['warm_file_h2d']; gc,rc,_=admission_limits(g)
        num=compare(raw,raw_ref,ids[row])
        cells[key]=dict(receipt=pin,outputs=r['out'],host_ops=len(admitted),weight_avoided=saved,
            operand_d2h=dx,operand_h2d=uy,actual_h2d=nominal-saved+uy,file=file,guest_mean=float(np.mean(
            [s['guest'] for s in steps[1:]])),host_peak=priced['host_peak'],allocator_peak=priced['reserved_peak'],
            board_mib=board_peak,cqes=priced['body_cqes'],prompt_check_d2h=sum(z[4] for z in v.values()),
            local_max_rel=max((z[2] for z in v.values()),default=0),repack_ms=sum(z[1] for z in v.values())/1e6,
            cpu_dot_mean_ms=float(np.mean(dot)),d2h_sync_mean_ms=float(np.mean(copy)),
            fixed_ram_floor=ram_only_floor(nominal,priced['pool']['ram']),
            entire_ram_pool_floor=ram_only_floor(nominal,rc-(8<<20)),
            any_placement_parent_file_floor=parent_floor(sum(z[3] for z in steps[0]['base']),gc-(8<<20),rc-(8<<20)),
            clock=clock([(s['start'],s['count'],s['ns']) for s in steps]),numerical=num)
    pairs={}
    for key,c in cells.items():
        if not key.endswith('C'):continue
        h=cells[key[:-1]+'H']; q=old['cells'][key[:-1]+'Q']; n=c['numerical']
        ratios={k:c['clock'][k]/h['clock'][k] for k in ('mean_ms','p95_ms')}
        ppl=100*float(np.expm1(n['nll']-q['suffix_nll']))
        stable=(n['outside']==n['argmax_changes']==n['up']['sets_changed']==n['down']['sets_changed']==0 and
                abs(n['vs_h_ppl_pct'])<=.1)
        pairs[key]=dict(ratio=ratios,selection_and_quality=stable,internal=stable and max(ratios.values())<=.95,
                vs_external_ppl_pct=ppl,external=(ppl<=1 and all(c['clock'][k]<q['clock'][k] for k in ratios)))
    return dict(cells=cells,pairs=pairs,advance=all(v['internal'] for v in pairs.values()),
                external=all(v['external'] for v in pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','external'):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.external),sort_keys=True,allow_nan=False))
