"""Qualify seven full W6 forwards, count actual band changes and export a compact replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.gate_route_cross import CELLS, PACK, RAW, ROSTER, effects, turnover
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.physical_cohort import PROMPT_DEV

PARENT='619e5f57baa1a4663ef583db712127650c8a622e4863e69e123ef4afb5497da4'
GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
SLICES={'prefill':slice(0,16),'suffix':slice(16,64)}


def read(root,path,pin):
    return json.loads(bound_bytes(root/path,pin,1<<20))


def ledger(root,name,pin,expected):
    rows=[line.split() for line in bound_bytes(root/name,pin,8192).decode().splitlines()]
    pins={n:h for h,n in rows}
    if set(pins)!=expected or len(rows)!=len(expected):raise ValueError('incomplete score ledger')
    return pins


def replay_counts(old,new):
    """Second count: sorted physical addresses and binary search, not bit masks."""
    a,b=(v.reshape(-1,59).astype('i8') for v in (old,new))
    offsets=448*np.arange(len(a))[:,None]
    pool=(offsets+np.sort(b,axis=1)).ravel()
    x=offsets+a
    equal=pool[np.minimum(np.searchsorted(pool,x),len(pool)-1)]==x
    lost=(~equal).sum(1)
    return np.bincount(lost,minlength=60).tolist()


def audit(root,parent,pin):
    prior=read(parent,'verified.json',PARENT)
    if prior['manifest']!=PACK or prior['primary']['advance'] is not False:raise ValueError('wrong W6 study')
    expected=lambda tags:{f'{t}/{f}.json' for t in tags for f in ('result','admission')}
    pp=ledger(parent,'receipts.sha256',prior['ledger'],expected(RAW))
    pins=ledger(root,'scores.sha256',pin,expected(CELLS)|{'routes.json'})
    roster=read(root,'routes.json',ROSTER)
    if pins['routes.json']!=ROSTER:raise ValueError('wrong roster receipt')
    natural={arm:read(parent,f'{arm}/result.json',h) for arm,h in RAW.items()}
    admissions={arm:read(parent,f'{arm}/admission.json',pp[f'{arm}/admission.json']) for arm in RAW}
    scopes=set();boots=set();losses={}
    for cell in CELLS:
        arm,tape=cell.split('-');model=natural[arm];donor=natural[tape]
        p=f'{cell}/result.json';m=f'{cell}/admission.json'
        v=read(root,p,pins[p]);meta=read(root,m,pins[m]);verify_admission(GPU,v['idle'])
        expect=dict(admissions[arm],raw=pins[p],route=tape,roster=ROSTER)
        if (meta!=expect or pp[f'{arm}/result.json']!=RAW[arm] or meta['arm']!=arm or v['gpu']!=GPU
            or v['panel']!=PROMPT_DEV or v['batches']!=donor['batches'] or v['phase_hashes']!=donor['phase_hashes']
            or any(v[k]!=model[k] for k in ('phase_policy','down_depths','mode','role','original','pack','map'))
            or v['batches'][0]['dense_file_bytes']!=5880938496 or v['batches'][0]['calls']!=224):
            raise ValueError('wrong arithmetic, donor tape, model or bill: '+cell)
        if (not v['scope'].startswith('run-') or not 0<v['peak']<=4<<30 or
            any(dict(z.split() for z in v['events'].splitlines())[k]!='0' for k in ('oom','oom_kill'))):
            raise ValueError('scope violation')
        t=np.asarray(v['target_losses'],'f8')
        if (t.shape!=(64,64) or not np.isfinite(t).all() or t.min()<0 or
            not np.array_equal(t.mean(1),v['windows']['micro']) or
            (arm==tape and not np.array_equal(t,donor['target_losses']))):raise ValueError('loss mismatch')
        losses[cell]=t;scopes.add(v['scope']);boots.add(v['boot'])
    if len(scopes)!=7 or len(boots)!=1:raise ValueError('missing isolated workers')
    phase_effects={};routes={}
    for arm in ('original','anchor'):
        phase_effects[arm]=effects(*(losses[k] for k in
            (f'{arm}-{arm}',f'table-{arm}',f'{arm}-table','table-table')))
        total=phase_effects[arm]['suffix']['total']['mean']
        if abs(total-prior['primary']['pairs'][arm]['suffix_nll'])>1e-12:raise ValueError('different natural contrast')
        layers=[]
        for i in range(32):
            data=[]
            for codec in (arm,'table'):
                h=natural[codec]['batches'][0]['selections'][str(i)]['hash']
                if roster[codec][i]!=h:raise ValueError('receipt points at different route')
                raw=bound_bytes(root/f'{codec}-{codec}/tapes/layer-{i}.bin',h,64*64*59*2)
                data.append(np.frombuffer(raw,'<u2').reshape(64,64,59))
            phases={}
            for phase,s in SLICES.items():
                a,b=[v[:,s] for v in data]
                counts=turnover(a,b)
                if replay_counts(a,b)!=counts['hist']:raise ValueError('independent address count differs')
                phases[phase]=counts
            layers.append(phases)
        totals={phase:{k:sum(z[phase][k] for z in layers) for k in
                 ('sites','unchanged','order_only','set_changed','replaced')} for phase in SLICES}
        routes[arm]=dict(layers=layers,totals=totals)
    return dict(ledger=pin,parent=PARENT,roster=ROSTER,scopes=len(scopes),effects=phase_effects,routes=routes,
        windows={cell:{k:x[:,s].mean(1).tolist() for k,s in SLICES.items()} for cell,x in losses.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','parent','out'):p.add_argument(k,type=Path)
    p.add_argument('ledger_hash')
    args=p.parse_args();result=audit(args.root,args.parent,args.ledger_hash)
    with args.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
