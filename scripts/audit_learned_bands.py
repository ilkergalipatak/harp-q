"""Portable verification from sealed routing metadata, logits and guest I/O; no model weights."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_gate_table_dev import Q4
from audit_w2_first import BANK,evaluate
from audit_w4_activation import GATE,array
from harpq.channel_bands import LEAF,SCORE
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT,MAPS,PACKED,QUALITY,SEED,decode_map,verify_order
from harpq.mistral_mixed import TRAIN_SHA
from harpq.physical_cohort import PROMPT_DEV
from harpq.qconfirm import check_placement
from harpq.w4_activation import CATALOG,FIT,distinct_windows
from learned_gate_external import GGUF,TOOL
from sweep_learned_bands import schedule

LEDGER=Path(__file__).resolve().parents[1]/'docs/evidence/mistral-learned-bands.sha256'
ARMS=('old8','old-full','random8','freq8','coact8','new-old8','new8','new0','new-full')


def audit(root,b1,w4,external,floor,channel):
    pins={n:h for h,n in (line.split() for line in LEDGER.read_text().splitlines())}
    def get(n):return read(root/n,pins[n],2<<20)
    scopes=set()
    def record(name):
        r=get(name+'/result.json');scope(r)
        if r['scope'] in scopes:raise ValueError('duplicate GPU scope')
        scopes.add(r['scope']);return r
    meta=external/'model-free';pan=w4/'panel';dev=array(meta/'dev.npy',PROMPT_DEV);gate=array(pan/'gate.npy',GATE);fit=array(pan/'fit.npy',FIT)
    ds=read(pan/'dev-seal.json','9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757')
    ss=read(pan/'seal.json','620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1')
    occupied=set()
    for arr,starts,pin,actual in [(fit,ss['panels']['fit']['starts'],FIT,ss['panels']['fit']['ids']),
            (gate,ss['panels']['gate']['starts'],GATE,ss['panels']['gate']['ids']),(dev,ds['starts'],PROMPT_DEV,ds['panel'])]:
        if arr.shape!=((32 if pin==FIT else 64),65) or len(starts)!=len(arr) or actual!=pin:raise ValueError('wrong panel')
        for idx in starts:
            seq=set(range(idx,idx+65))
            if seq&occupied:raise ValueError('overlapping windows')
            occupied.update(seq)
    if ss['source']!=TRAIN_SHA or ds['source']!=TRAIN_SHA:raise ValueError('wrong corpus')
    for x,y in ((fit,gate),(fit,dev),(gate,dev)):distinct_windows(x,y)
    fm=get('fit/manifest.json');cat=get('bank/catalog.json')
    if ((fm['format'],fm['source'],fm['seed'],fm['fit'],record('fit')['manifest'])!=('HQPM0001',MANIFEST,SEED,FIT,MAPS) or
        (cat['format'],cat['source'],cat['maps'],cat['up'],record('bank')['catalog'])!=('HQPM-JOINT1',BANK,MAPS,CATALOG,PACKED)):
        raise ValueError('wrong fit ancestry')
    stats=load(root/'fit/stats.npz',fm['stats'],32<<20);bank=read(b1/'bank/manifest.json',BANK)['matrices']
    for i in range(32):
        c,s=(stats[f'L{i}_{k}'] for k in ('counts','sketch'))
        if (c.shape!=(14336,) or s.shape!=(14336,64) or c.dtype!='i4' or s.dtype!='i2' or c.min()<0 or
                c.max()>2048 or c.sum()!=2048*1024 or np.any(abs(s)>c[:,None])):raise ValueError('wrong firing statistics')
        maps=[decode_map(bound_bytes(root/'fit'/(k:=f'L{i:02d}.{m}'),fm['maps'][k],32768),i) for m in ('freq','coact')]
        verify_order(c,s,*maps);v=cat['layers'][str(i)];donor=bank[f'model.layers.{i}.mlp.down_proj']
        if (v['identity']!={k:donor['sha'][k] for k in ('g0','t1','t2','t3')} or v['map']!=fm['maps'][f'L{i:02d}.coact'] or
                len(v['pages'])!=112 or any(len(p)!=6 for p in v['pages'])):raise ValueError('wrong refitted catalog')
    qc=record('gate-q4');qdev=read(floor/'q4.json',Q4)
    if (qc['tool'],qc['gguf'],qc['inputs'],len(qc['parts']),qdev['panel'])!=(TOOL,GGUF,GATE_INPUT,2,PROMPT_DEV):
        raise ValueError('wrong external comparator')
    for j,(wire,_,log) in zip((0,32),qc['parts'],strict=True):
        if sha256(' '.join(map(str,gate[j:j+32,:64].ravel())).encode()).hexdigest()!=wire:raise ValueError('different Q4 inputs')
        check_placement({},33,bound_bytes(root/'gate-q4'/f'part{j}.stderr',log,1<<20).decode())
    old=read(channel/'score/result.json',SCORE);panels={};scores={};w=None
    for phase,ids,inp,control in [('score',dev,INPUT,np.array(qdev['rows'])),
            ('gate',gate,GATE_INPUT,evaluate(root/'gate-q4','q4',qc['output'],gate)[0])]:
        r=record(phase);scores[phase]=r;path=root/phase
        if ((r['inputs'],r['manifest'],r['fit'],r['maps'],r['refit'])!=(inp,MANIFEST,CATALOG,MAPS,PACKED) or
            sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()!=inp or set(r['pins'])!=set(ARMS) or
            r['reference_bytes']!=old['reference_bytes'] or r['physical_bytes']!={str(i):97849344 for i in range(32)}):
            raise ValueError('unmatched scoring graph')
        for arm in ARMS:
            rr=r['routes'][arm]
            if set(rr)!=set(NAMES):raise ValueError('incomplete FFN execution')
            for n,g in rr.items():
                if n.endswith('up_proj') and not arm.endswith('full') and arm!='new0':
                    if not (len(g)==2 and g[0]==8 and 0<=g[1]<=1):raise ValueError('incorrect selectivity')
                elif g!=('diag' if n.endswith('gate_proj') else 'paired-'+arm if n.endswith('down_proj') else 'base' if arm=='new0' else 'full'):
                    raise ValueError('wrong precision path')
        wi=load(path/'witness.npz',r['witness'],12<<20);routes=np.stack([wi[f'L{i:02d}_routes'] for i in range(32)])
        if routes.shape!=(32,64,64,8) or routes.dtype!='u1' or routes.max()>=112 or not (np.diff(routes.astype('i2'),axis=-1)>0).all():
            raise ValueError('invalid selected groups')
        if phase=='score':
            w=wi
            for arm,legacy in [('old8','bands8'),('old-full','dense')]:
                x=load(path/(arm+'.npz'),r['pins'][arm],16<<20);y=load(channel/'score'/(legacy+'.npz'),old['pins'][legacy],16<<20)
                if any(not np.array_equal(x[k],y[k]) for k in x):raise ValueError('frozen baseline drift')
        losses={k:evaluate(path,k,r['pins'][k],ids)[0] for k in ARMS}
        panels[phase]=dict(q4=float(np.exp(control[:,16:].mean())),arms={k:dict(ppl=float(np.exp(v[:,16:].mean())),vs_old=contrast(v,losses['old8']),
                vs_q4=contrast(v,control)) for k,v in losses.items()})
    roles={}
    for phase,label,ids in [('score','isolate',dev),('gate','isolate-gate',gate)]:
        rr=record(label);prev=scores[phase];path=root/label
        if (any(rr[k]!=prev[k] for k in ('inputs','manifest','maps','refit','fit','reference_bytes','physical_bytes')) or
                set(rr['pins'])!={'new8','new-full','new-uphi','new-downhi'}):raise ValueError('different role experiment')
        for k in ('new8','new-full'):
            x=load(path/(k+'.npz'),rr['pins'][k],16<<20);y=load(root/phase/(k+'.npz'),prev['pins'][k],16<<20)
            if any(not np.array_equal(x[t],y[t]) for t in x) or rr['routes'][k]!=prev['routes'][k]:raise ValueError('role control drift')
        ref,rep=[load(p/'witness.npz',r['witness'],12<<20) for p,r in ((path,rr),(root/phase,prev))]
        if ref.keys()!=rep.keys() or any(not np.array_equal(ref[k],rep[k]) for k in ref):raise ValueError('changed role control witnesses')
        for k in ('new-uphi','new-downhi'):
            if (set(rr['routes'][k])!=set(NAMES) or any(g!=('diag' if n.endswith('gate_proj') else 'paired-'+k)
                    if not n.endswith('up_proj') else not (len(g)==2 and g[0]==8 and 0<=g[1]<=1) for n,g in rr['routes'][k].items())):
                raise ValueError('wrong role selection')
        l={k:evaluate(path,k,h,ids)[0] for k,h in rr['pins'].items()}
        roles[phase]=dict(arms={k:dict(ppl=float(np.exp(v[:,16:].mean())),vs_primary=contrast(v,l['new8'])) for k,v in l.items()},
                          up_vs_down=contrast(l['new-uphi'],l['new-downhi']))
    errors={};statuses={};healthy=None
    for case in ('physical','fallback'):
        r=record(case);outs=load(root/case/'outputs.npz',r['output'],10<<20);status={};mx=0.
        if (r['score'],r['bank'],r['mapbytes'])!=(QUALITY,PACKED,1<<20):raise ValueError('wrong physical source or map I/O')
        for i in range(32):
            prefix=f'L{i:02d}_';m=r['layers'][str(i)];ids=w[prefix+'routes'][0,16].tolist()
            state={0:'missing',17:'invalid'}.get(i,'applied') if case=='fallback' else 'applied'
            charge=0 if state=='missing' else 4*LEAF
            if (m['calls']!=[[j,state,charge] for j in ids] or (m['base'],m['child'],m['side'])!=(33619968,8*charge,4096)):
                raise ValueError('unaccounted physical packet')
            status[state]=status.get(state,0)+8
            for k in (('up','dx','down') if state=='applied' else ('down',)):
                key=prefix+k;v=outs[key];ref=(w[key] if state=='applied' else outs[prefix+'fallback_ref']).astype('f8')
                if ref.shape!=v.shape or not np.isfinite(v).all():raise ValueError('invalid operator witness')
                e=float(np.linalg.norm(v-ref)/np.linalg.norm(ref))
                if not e<2e-5:raise ValueError('wrong physical result')
                if healthy is not None and state=='applied' and not np.array_equal(v,healthy[key]):raise ValueError('unaffected layer changed')
                mx=max(mx,e)
        errors[case]=mx;statuses[case]=status
        if case=='physical':healthy=outs
    clocks={};totals={};calls={}
    for j,(g,rev) in enumerate(((4,False),(2,False),(2,True),(4,True)),1):
        files,plans=schedule(meta,b1/'bank',w4/'fit',root/'bank',root/'score',g,rev);r=get(f'io-{j}/receipt.json')
        if (r['plans']!=plans or r['files']!=[[n,k,z,h] for n,k,z,_,h,*_ in files] or len(r['sweeps'])!=9 or
            r['scope'] in scopes or (r['host_gib'],r['lanes'],r['swap'],r['chunk'])!=(g,8,0,2<<20) or
            not 0<r['peak']<=g<<30 or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):raise ValueError('wrong sweep')
        scopes.add(r['scope'])
        for seq,(plan,sw) in enumerate(zip(plans,r['sweeps'],strict=True)):
            sz=[files[h][2] for h in plan];bill=sum(sz);count=sum((z+(2<<20)-1)//(2<<20) for z in sz)
            if not (bill==sw['guest']==sw['bytes']=={4:429785088,2:2229600256}[g] and count==sw['calls'] and sw['ns']>0):
                raise ValueError('unmatched guest accounting')
            totals[g]=bill;calls[g]=count
            if seq:clocks.setdefault(g,[]).append(sw['ns']/1e6)
    return dict(panels=panels,roles=roles,errors=errors,selected=statuses,scopes=len(scopes),
        storage={g:dict(bytes=totals[g],calls=calls[g],mean_ms=float(np.mean(v)),p95_ms=float(np.percentile(v,95)),n=len(v)) for g,v in clocks.items()},
        internal_replication=all(p['arms']['new8']['vs_old']['upper95_nll']<0 for p in panels.values()),
        primary_pass=bool(panels['score']['arms']['new8']['vs_old']['upper95_nll']<0 and
            panels['score']['arms']['new8']['vs_q4']['upper95_pct']<=1 and totals[4]<=430000000))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','b1','w4','external','floor','channel'):p.add_argument(n,type=Path)
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
