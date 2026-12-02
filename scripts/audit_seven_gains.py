"""Independent arithmetic, controls, budgets and operator verification on either host."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import MANIFEST,INPUT,read,load,scope
from audit_gate_table_dev import Q4
from audit_w2_first import evaluate
from audit_w4_activation import GATE,array
from harpq.attention_funding import GROUPS,attention_depth
from harpq.band_gains import ARMS,PAGE,read_gains
from harpq.channel_bands import LEAF
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import MAPS,PACKED,QUALITY,GATE_INPUT
from harpq.physical_cohort import PROMPT_DEV
from harpq.w4_activation import CATALOG,FIT,distinct_windows
from sweep_learned_bands import schedule

DONOR_GATE='284f305d57989b3467073e1290d128bbdb5e036a9e6e4af7197283e00e5dd985'
GATE_Q4='4ad7540988eb2e438566c1d6280161cc80a4f3185eae98e93e6cfddf10a8ea9c'


def identical(path,k,r,other,q,prior):
    def arrays(p,n,h):return load(p/(n+'.npz'),h,16<<20)
    x=arrays(path,k,r['pins'][k]);y=arrays(other,q,prior['pins'][q])
    if x.keys()!=y.keys() or any(not np.array_equal(x[t],y[t]) for t in x):raise ValueError('changed frozen control: '+k)


def audit(root,lb,b1,w4,ext,floor,swap=False):
    ledger=Path(__file__).resolve().parents[1]/'docs/evidence'
    name='attention-funding' if swap else 'seven-gains'
    pins={n:h for h,n in (line.split() for line in (ledger/('mistral-'+name+'.sha256')).read_text().splitlines())}
    def get(n):return read(root/n,pins[n],4<<20)
    scopes=set()
    def gpu(case):
        r=get(case+'/result.json');scope(r)
        if r['scope'] in scopes:raise ValueError('reused GPU process')
        scopes.add(r['scope']);return r
    meta=ext/'model-free';dev=array(meta/'dev.npy',PROMPT_DEV);gate=array(w4/'panel/gate.npy',GATE);cal=array(w4/'panel/fit.npy',FIT)
    for x,y in ((cal,dev),(cal,gate),(gate,dev)):distinct_windows(x,y)
    ix=read(meta/'manifest.json',MANIFEST)['matrices']
    eq=read(floor/'q4.json',Q4);qg=read(lb/'gate-q4/result.json',GATE_Q4)
    if eq['panel']!=PROMPT_DEV or qg['inputs']!=GATE_INPUT:raise ValueError('wrong external panels')
    q4=[np.asarray(eq['rows']),evaluate(lb/'gate-q4','q4',qg['output'],gate)[0]]
    table_pin=None;extra={};panels={};scored={};prefill={}
    if not swap:
        fm=get('fit/manifest.json');f=gpu('fit');table_pin=pins['fit/manifest.json']
        if (fm['format'],fm['maps'],fm['bank'],fm['fit'],f['pages'])!=('HQG70001',MAPS,PACKED,FIT,table_pin):raise ValueError('bad gain ancestry')
        vs=[]
        for i in range(32):
            n=f'L{i:02d}.gain';v=read_gains(bound_bytes(root/'fit'/n,fm['pages'][n],PAGE),i,PACKED);vs.append(v)
        local=np.array([f['local'][str(i)] for i in range(32)])
        if local.shape!=(32,5) or not np.isfinite(local).all() or local.min()<0:raise ValueError('unusable calibration')
        extra=dict(cold_pages=32*PAGE,fit_mean_errors=local.mean(0).tolist(),fit_improved=int((local[:,4]<local[:,2]).sum()),
                   nonidentity_pct=[float(100*(v!=1).mean()) for v in np.stack(vs).transpose(1,0,2)])
        unit=get('unit/manifest.json')
        if (unit['fit'],unit['bank'],unit['maps'],unit['format'])!=(None,PACKED,MAPS,'HQG70001'):raise ValueError('wrong unit control')
        for i in range(32):
            n=f'L{i:02d}.gain'
            if not np.all(read_gains(bound_bytes(root/'unit'/n,unit['pages'][n],PAGE),i,PACKED)==1):raise ValueError('not a unit page')
    primary='w6-23' if swap else 'both7';control='w8-8' if swap else 'new8'
    for j,(panel,ids,h,pref) in enumerate([('score',dev,INPUT,QUALITY),('gate',gate,GATE_INPUT,DONOR_GATE)]):
        phase=('swap-gate' if j else 'swap') if swap else panel
        p=root/phase;r=gpu(phase);scored[panel]=r;prev=read(lb/panel/'result.json',pref)
        if ((r['manifest'],r['inputs'],r['fit'],r['maps'],r['refit'])!=(MANIFEST,h,CATALOG,MAPS,PACKED) or
            sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()!=h or r['physical_bytes']!=prev['physical_bytes'] or
            r['reference_bytes']!=prev['reference_bytes'] or set(r['pins'])!=set(GROUPS if swap else ARMS)):
            raise ValueError('wrong scorer, budget or graph')
        identical(p,control,r,lb/panel,'new8',prev)
        if swap:identical(p,'w8-full',r,lb/panel,'new-full',prev)
        else:
            identical(p,'plain7',r,p,'identity7',r)
            u=gpu('unit-'+panel)
            if ((u['inputs'],u['tables'],u['refit'])!=(h,pins['unit/manifest.json'],PACKED) or set(u['pins'])!={'identity7'}
                    or u['routes']['identity7']!=r['routes']['identity7'] or u['reference_bytes']!=r['reference_bytes']):
                raise ValueError('unit-page worker differs')
            identical(root/('unit-'+panel),'identity7',u,p,'plain7',r)
            if r['tables']!=table_pin or r['routes']['plain7']!={n:('paired-plain7' if n.endswith('down_proj') else g) for n,g in r['routes']['identity7'].items()}:
                raise ValueError('identity control changed routing')
        w=load(p/'witness.npz',r['witness'],24<<20)
        counts=np.array([[np.unique(row[:16]).size for row in w[f'L{i:02d}_'+('routes' if swap else 'seven')]] for i in range(32)])
        prefill[panel]=dict(largest_layer_groups=int(counts.max()),mean_layer_groups=float(counts.mean()),
                max_down_stash_bytes=int(counts.max()*3*LEAF),mean_framed_child_bytes=float(counts.sum(0).mean()*4*LEAF))
        for arm in r['pins']:
            rr=r['routes'][arm]
            if set(rr)!=set(NAMES):raise ValueError('incomplete FFN')
            if swap and r['attention'][arm]!={n:attention_depth(arm,n) for n in ix if n not in NAMES}:raise ValueError('incorrect attention depth')
            for n,g in rr.items():
                if n.endswith('up_proj'):
                    if swap:
                        if g!=GROUPS[arm]:raise ValueError('incorrect band count')
                    elif g[0]!=(8 if arm=='new8' else 7):raise ValueError('incorrect seven/frozen count')
                    elif arm=='both7' and g[1]!=sha256(w[f'L{int(n.split(".")[2]):02d}_seven'].tobytes()).hexdigest():raise ValueError('changed learned route')
                elif g!=('diag' if n.endswith('gate_proj') else 'paired-'+arm):raise ValueError('incorrect progressive path')
        loss={k:evaluate(p,k,hsh,ids)[0] for k,hsh in r['pins'].items()};base='w6-8' if swap else 'plain7'
        panels[panel]=dict(q4=float(np.exp(q4[j][:,16:].mean())),arms={k:dict(ppl=float(np.exp(v[:,16:].mean())),
                    incumbent=contrast(v,loss[control]),base=contrast(v,loss[base]),q4=contrast(v,q4[j])) for k,v in loss.items()})
    tag='swap-paid' if swap else 'score';src=scored['score'];pin=pins[tag+'/result.json']
    if swap:
        rep=gpu(tag);identical(root/tag,primary,rep,root/'swap',primary,src)
        if (set(rep['pins'])!={primary} or rep['attention']!={primary:src['attention'][primary]} or
            rep['routes']!={primary:src['routes'][primary]} or rep['reference_bytes']!={n:(sum(m['size'][:3]) if n not in NAMES else src['reference_bytes'][n]) for n,m in ix.items()}):
            raise ValueError('unmatched three-stage-only run')
        wa,wb=(load(root/p/'witness.npz',r['witness'],24<<20) for p,r in [('swap',src),(tag,rep)])
        if wa.keys()!=wb.keys() or any(not np.array_equal(v,wb[k]) for k,v in wa.items()):raise ValueError('restricted routes or operands differ')
        src=rep
    w=load(root/tag/'witness.npz',src['witness'],24<<20);count=23 if swap else 7;op={}
    for case in (['swap-op'] if swap else ['physical','faults']):
        r=gpu(case);out=load(root/case/'outputs.npz',r['output'],10<<20);mx=0.;total=0
        if (r['mapbytes'],r['bank'],r['score'])!=(1<<20,PACKED,pin):raise ValueError('wrong direct source')
        for i in range(32):
            k=f'L{i:02d}_';m=r['layers'][str(i)]
            route=w[k+('routes' if swap else 'seven')]
            if route.shape!=(64,64,count) or route.max()>=112 or not (np.diff(route.astype('i2'),axis=-1)>0).all():raise ValueError('invalid route')
            mode={0:'missing',17:'invalid'}.get(i,'applied') if case=='faults' else 'applied'
            size=0 if mode=='missing' else 4*LEAF;total+=m['child']
            if not swap and (r['tables']!=table_pin or r['gain_pages'][str(i)]!=(['missing',0] if case=='faults' and i==0 else ['ok',PAGE])):
                raise ValueError('wrong physical gain')
            if (m['calls']!=[[v,mode,size] for v in route[0,16].tolist()] or
                (m['base'],m['side'],m['child'])!=(33619968,4096,count*size)):raise ValueError('wrong or extra physical leaves')
            for kind in (('up','dx','down') if mode=='applied' else ('down',)):
                key=k+kind;y=out[key];ref=(w[key+('' if swap else '7')] if mode=='applied' else out[k+'fallback_ref']).astype('f8')
                if y.shape!=ref.shape:raise ValueError('wrong projected shape')
                err=float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
                if not err<2e-5:raise ValueError('physical projection mismatch')
                mx=max(mx,err)
        op[case]=dict(max_rel=mx,child_bytes=total)
    times={};bills={};prefix='swap-io-' if swap else 'io-'
    for j,(g,rev) in enumerate(((4,False),(2,False),(2,True),(4,True)),1):
        kw={'funded_score' if swap else 'gain_score':pin}
        files,plans=schedule(meta,b1/'bank',w4/'fit',lb/'bank',root/tag,g,rev,**kw);r=get(prefix+str(j)+'/receipt.json')
        if (r['scope'] in scopes or r['plans']!=plans or r['files']!=[[n,k,z,h] for n,k,z,_,h,*_ in files] or len(r['sweeps'])!=9
                or (r['host_gib'],r['lanes'],r['swap'],r['chunk'])!=(g,8,0,2<<20) or not 0<r['peak']<=g<<30
                or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):raise ValueError('bad I/O scope')
        scopes.add(r['scope'])
        for seq,(plan,sw) in enumerate(zip(plans,r['sweeps'],strict=True)):
            sz=[files[k][2] for k in plan];bill=sum(sz);want=({2:1752498176,4:0} if swap else {2:2082799616,4:299630592})[g]+32*count*4*LEAF
            if not (sw['guest']==sw['bytes']==bill==want and sw['calls']==sum((v+(2<<20)-1)//(2<<20) for v in sz) and sw['ns']>0):
                raise ValueError('unmatched OS counter')
            bills[g]=bill
            if seq:times.setdefault(g,[]).append(sw['ns']/1e6)
    return dict(panels=panels,fit=extra,prefill=prefill,operators=op,scopes=len(scopes),storage={g:dict(bytes=bills[g],mean_ms=float(np.mean(v)),
                p95_ms=float(np.percentile(v,95)),timed=len(v)) for g,v in times.items()},
        internal=all(p['arms'][primary]['incumbent']['upper95_nll']<0 and (swap or p['arms'][primary]['base']['upper95_nll']<0) for p in panels.values()),
        external=panels['score']['arms'][primary]['q4']['upper95_pct']<=1 and bills[4]<=430000000)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','lb','b1','w4','ext','floor'):p.add_argument(n,type=Path)
    p.add_argument('--swap',action='store_true');print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
