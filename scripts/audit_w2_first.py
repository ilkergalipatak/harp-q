"""Model-free, paired audit of quantizer endpoints and optionally direct CUDA histories."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_ffn_floor_followup import QUALITY
from audit_gate_table_dev import Q4
from audit_qcompact import LIB
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.ffn_floor import NAMES,contrast,recover
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import spans
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS
from harpq.physical_cohort import PROMPT_DEV
from harpq.qsmall import admission_limits
from harpq.w2_first import TAGS,size
from harpq.w2_first import role_arm

BANK='8e6085ea9ff4e54179940d8bc6b96eeaf41ad8826d4380e862524ab7f6c2b6ea'
RESULT='543576fb9075e8f3465e26f23c258453dd43391abb1874124720be54dc74e038'
BUILD='46f50b958bfbdc18bdf82184d527dff0f1e0ff59d72cacb1f013c18ce5235d34'
KERNEL='da3c18c2360f4e352780679e7f878372da42729a2479cfb08028c44ed175cfc8'
CORRECT='c9788b681cef55f5bdd636a78bee0c7c351f256681abad07451b09f48395a224'
ARMS={'s2':('s',1),'g2':('g',1),'s4':('s',2),'g4':('g',2),'t4':('t',2),'t6':('t',3),'t8':('t',4)}
CELLS=(('t4',0,4),('t4',32,2),('g2',0,4),('t4',0,2),('t4',32,4),('g2',32,4))

def evaluate(folder,key,pin,ids,*,rows=64):
    v=load(folder/(key+'.npz'),pin,16<<20)
    if set(v)!={'known','last','lz','top'}:raise ValueError('incomplete predictions')
    loss=recover(v,ids,rows=rows);x=v['last'].astype('f8');m=x.max(1)
    if (not np.array_equal(v['top'][:,-1],x.argmax(1)) or
            not np.allclose(v['lz'][:,-1],m+np.log(np.exp(x-m[:,None]).sum(1)),rtol=0,atol=1e-10)):
        raise ValueError('blind final vocabulary mismatch')
    return loss,v['top']

def traffic(costs,slots,warm):
    tier={n:slots[n][0] if warm and n in slots else 'disk' for n in costs}
    return [sum(z[0] for n,z in costs.items() if tier[n]=='disk'),
            sum(z[1] for n,z in costs.items() if tier[n]!='gpu')]

def audit(root,old,meta,*,native=False,followup=False,location=False,exceptions=False):
    if exceptions and not (native and location):raise ValueError('exceptions require native, follow-up and location references')
    if location and not followup:raise ValueError('location requires the sealed all-role controls')
    ix=read(meta/'manifest.json',MANIFEST)['matrices']
    ids=np.load(BytesIO(bound_bytes(meta/'dev.npy',PROMPT_DEV,65536)),allow_pickle=False)
    q=read(old/'q4.json',Q4);q4=np.array(q['rows'])
    if q['panel']!=PROMPT_DEV or sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()!=INPUT:raise ValueError('wrong panel')
    prev=read(old/'quality-run/result.json',QUALITY)
    ctrl={k:evaluate(old/'quality-run',k,prev['pins'][k],ids)[0] for k in ('base','full')}
    bank=read(root/'bank/manifest.json',BANK);mats=bank['matrices'];b=read(root/'bank/build.json',BUILD)
    r=read(root/'quality/result.json',RESULT);scope(r);scope(b);seen={r['scope'],b['scope']}
    if (len(seen)!=2 or b['manifest']!=BANK or bank['format']!='HQBF0001' or bank['shards']!={n:z[1] for n,z in SHARDS.items()}
            or (r['manifest'],r['inputs'],r['fit'])!=(MANIFEST,INPUT,BANK) or set(mats)!=set(NAMES) or
            any(set(r[k])!=set(ARMS) for k in ('pins','routes')) or r['reference_bytes']!={
            n:sum(mats[n]['sizes'].values()) if n in mats else sum(v['size']) for n,v in ix.items()}):
        raise ValueError('wrong graph, encoder or split')
    tags={t for stack in TAGS.values() for t in stack}
    for n,m in mats.items():
        rows,c=ix[n]['shape'];e=m['sse']
        if (m['shape']!=[rows,c] or m['sizes']!={k:rows//128*size(c,k) for k in tags}
                or set(m['sha'])!=tags or any(not re.fullmatch('[0-9a-f]{64}',h) for h in m['sha'].values())
                or set(e)!=tags or any(not np.isfinite(v) or v<=0 for v in e.values())
                or not (e['t3']<=e['t2']<=e['t1']<e['g0'] and e['s1']<e['s0'] and e['g1']<e['g0'])):
            raise ValueError('encoder stage inventory or distortion')
    scores={};tops={};out={};costs={}
    for arm,(mode,depth) in ARMS.items():
        if r['routes'][arm]!={n:depth for n in NAMES}:raise ValueError('missing matrix in endpoint')
        loss,top=evaluate(root/'quality',arm,r['pins'][arm],ids);scores[arm]=loss;tops[arm]=top
        costs[arm]={n:cost(mats[n],mode,depth) if n in mats else sizes(m,4) for n,m in ix.items()}
        candidate=costs[arm]
        out[arm]=dict(ppl=float(np.exp(loss[:,16:].mean())),vs_q4=contrast(loss,q4),
            vs_stock_w2=contrast(loss,ctrl['base']),vs_stock_w4=contrast(loss,ctrl['full']),
            ffn_framed=sum(candidate[n][0] for n in mats),ffn_compact=sum(candidate[n][1] for n in mats))
    result=dict(arms=out,stock_ppl={k:float(np.exp(v[:,16:].mean())) for k,v in ctrl.items()},
                q4_ppl=float(np.exp(q4[:,16:].mean())),q4_margin_pct=1.,
                internal=out['g2']['vs_stock_w2']['upper95_nll']<0 and out['t4']['vs_stock_w4']['upper95_nll']<0,
                external_t4=out['t4']['vs_q4']['upper95_pct']<=1,external_g2=out['g2']['vs_q4']['upper95_pct']<=1,
                stock_ffn_framed={str(d):sum(sizes(ix[n],d)[0] for n in NAMES) for d in (1,2)},
                build_host_peak=b['host_peak'],quality_gpu_peak=r['gpu_peak'],quality_host_peak=r['host_peak'])
    if followup:
        w=read(root/'witness/result.json',sha256_file(root/'witness/result.json'));scope(w)
        if ((w['bank'],w['b1'])!=(BANK,KERNEL) or w['scope'] in seen or not 0<w['host_peak']<=2<<30
            or set(w['checks'])!={f'{n}/{arm}/{t}' for n in NAMES[:3] for arm in ARMS for t in (1,3)}
            or any(len(v)!=2 or not np.isfinite(v).all() or not 0<=v[0]<=1e-5 or not 0<=v[1]<=2e-4 for v in w['checks'].values())):
            raise ValueError('incomplete independent packed operator witness')
        seen.add(w['scope']);result['witness_max']=np.max(list(w['checks'].values()),axis=0).tolist()
        sidepin=sha256_file(root/'side/manifest.json');sd=read(root/'side/manifest.json',sidepin)
        ss=read(root/'side/scope.json',sha256_file(root/'side/scope.json'))
        if (ss['scope'] in seen or not re.fullmatch(r'run-[\w-]+\.scope',ss['scope']) or not 0<ss['host_peak']<=4<<30
                or any(dict(s.split() for s in ss['events'].splitlines())[k]!='0' for k in ('oom','oom_kill')) or
                (sd['format'],sd['seed'],sd['bank'])!=('HQSX0001',520066,BANK) or set(sd['matrices'])!=set(NAMES)
                or any(set(v)!={'top','random'} or any(not re.fullmatch('[0-9a-f]{64}',s) for s in v.values())
                for v in sd['matrices'].values())):raise ValueError('incomplete independent exact-value overlay')
        seen.add(ss['scope']);result['sidepin']=sidepin
        for phase in ('hybrid','sparse'):
            p=root/phase;post=read(p/'result.json',sha256_file(p/'result.json'));scope(post)
            hybrid=phase=='hybrid'
            arms=[k+'-'+label for k in (('s4','g4') if hybrid else ('s4','g2','t4','t6'))
                  for label in (('gate','up','down') if hybrid else ('top','random'))]
            if (post['scope'] in seen or (post['inputs'],post['manifest'],post['fit'])!=(INPUT,MANIFEST,BANK)
                    or (not hybrid and post['sidepin']!=sidepin) or any(set(post[k])!=set(arms) for k in ('pins','routes'))
                    or post['reference_bytes']!={n:sum(mats[n]['sizes'][k] for k in ('s0','s1','g0','g1')) if hybrid and n in mats
                       else r['reference_bytes'][n]+(8192 if not hybrid and n in mats else 0) for n in ix}):
                raise ValueError('wrong follow-up graph')
            seen.add(post['scope']);cells={};losses={}
            for arm in arms:
                base=arm.split('-')[0]
                routes={n:(role_arm(arm,n) if hybrid else [arm,256,4096]) for n in NAMES}
                if post['routes'][arm]!=routes:raise ValueError('wrong per-matrix intervention')
                actual,_=evaluate(p,arm,post['pins'][arm],ids);losses[arm]=actual
                cells[arm]=dict(ppl=float(np.exp(actual[:,16:].mean())),vs_parent=contrast(actual,scores[base]),
                    vs_q4=contrast(actual,q4),ffn_framed=sum(costs[role_arm(arm,n) if hybrid else base][n][0]
                        +(0 if hybrid else 4096) for n in NAMES))
            if not hybrid:
                for arm in arms[::2]:cells[arm]['vs_random']=contrast(losses[arm],losses[arm.replace('top','random')])
            result[phase]=cells
        if location:
            p=root/'split';z=read(p/'result.json',sha256_file(p/'result.json'));scope(z)
            arms=[k+'-'+t for k in ('s4','t4') for t in ('gate','up','down')]
            if (z['scope'] in seen or (z['inputs'],z['manifest'],z['fit'],z['sidepin'])!=(INPUT,MANIFEST,BANK,sidepin)
                or any(set(z[k])!=set(arms) for k in ('pins','routes')) or z['reference_bytes']!={
                n:v+4096*(n in mats) for n,v in r['reference_bytes'].items()}):raise ValueError('wrong role-only overlay')
            seen.add(z['scope']);split={}
            for arm in arms:
                k,role=arm.split('-');want={n:([k+'-top',256,4096] if n.endswith('.mlp.'+role+'_proj') else [k,0,0]) for n in NAMES}
                if z['routes'][arm]!=want or sum(v[2] for v in want.values())!=131072:raise ValueError('unexpected exception pages')
                l,_=evaluate(p,arm,z['pins'][arm],ids)
                split[arm]=dict(ppl=float(np.exp(l[:,16:].mean())),vs_all=contrast(l,losses[k+'-top']),
                       vs_q4=contrast(l,q4),vs_parent=contrast(l,scores[k]),ffn_framed=out[k]['ffn_framed']+131072)
            result['location']=split
    if not native:return result
    hist={};budget_pins={}
    cells=[('native',*v) for v in CELLS]
    if exceptions:cells += [('exception',arm,j,4) for arm,j in [('t4',0),('s4',32),('s4',0),('t4',32)]]
    for kind,arm,j,g in cells:
        key=f'{kind}-{arm}-{j}-{g}';p=root/key;pin=sha256_file(p/'result.json');a=read(p/'result.json',pin);scope(a)
        ex=kind=='exception';gc,rc,cap=admission_limits(g);cc=costs[arm]
        slots=placement(cc,gc-(8<<20)-(32*1536 if ex else 0),rc-(8<<20));steps=a['steps']
        if (a['scope'] in seen or (a['arm'],a['row'],a['gib'],a['inputs'],a['manifest'],a['bank'],a['kernel'],a['b1'])
                !=(arm,j,g,INPUT,MANIFEST,BANK,LIB,KERNEL) or a['slots']!={n:list(v) for n,v in slots.items()}
                or not 0<a['host_peak']<=g<<30 or not 0<a['gpu_peak']<=cap or a['embedding_bytes']!=64*8192
                or [step[:4] for step in steps]!=[[lo,hi,*traffic(cc,slots,bool(lo))] for lo,hi in spans()]
                or any(len(step)!=5 or step[4]<=0 for step in steps)):raise ValueError('wrong native history, traffic or cap')
        seen.add(a['scope']);z=np.load(BytesIO(bound_bytes(p/'scores.npy',a['output'],9<<20)),allow_pickle=False)
        if z.dtype!='f4' or z.shape!=(64,32000) or not np.isfinite(z).all():raise ValueError('incomplete logits')
        if budget_pins.setdefault((kind,arm,j),a['output'])!=a['output']:raise ValueError('cache budget changed identical-history logits')
        if ex:
            if ((a['side'],a['correction'])!=(sidepin,CORRECT) or a['pages']!=[
                [131072,49152,32*(k+1),32] for k in range(len(steps))]):raise ValueError('unpaid or repeated sparse acquisition')
            ref,top=evaluate(root/'split',arm+'-down',read(root/'split/result.json',sha256_file(root/'split/result.json'))['pins'][arm+'-down'],ids)
        else:ref,top=scores[arm],tops[arm]
        l=token_losses(z[None],ids[j:j+1,1:])[0];err=abs(l[16:]-ref[j,16:])
        moves=int((z.argmax(1)[16:]!=top[j,16:]).sum());dt=np.array([s[4] for s in steps[1:]])/1e6
        hist[key]=dict(pin=pin,greedy_changes=moves,mean_abs_nll=float(err.mean()),max_abs_nll=float(err.max()),
                warm_file_h2d=traffic(cc,slots,True),cold_file_h2d=traffic(cc,slots,False),
                host_peak=a['host_peak'],gpu_peak=a['gpu_peak'],mean_ms=float(dt.mean()),p95_ms=float(np.quantile(dt,.95)),
                passed=bool(not moves and err.max()<=.15 and err.mean()<=.03))
        if ex:hist[key]['page_cold_file_h2d']=a['pages'][0][:2];hist[key]['page_warm_file_h2d']=[0,0]
    if exceptions:
        p=root/'exception-witness/result.json';w=read(p,sha256_file(p));scope(w)
        if ((w['bank'],w['b1'],w['side'],w['correction'])!=(BANK,KERNEL,sidepin,CORRECT) or w['scope'] in seen
            or not 0<w['host_peak']<=2<<30 or w['page_bill']!=[12288,4608] or set(w['checks'])!={
                f'{j}/{m}/{t}' for j in (0,1,31) for m in ('s','t') for t in (1,3)} or
            any(len(v)!=2 or not np.isfinite(v).all() or not 0<=v[0]<=1e-5 or not 0<=v[1]<=2e-4 for v in w['checks'].values())):
            raise ValueError('sparse projection oracle or page reuse')
        result['exception_witness_max']=np.max(list(w['checks'].values()),axis=0).tolist()
    return {**result,'native':hist,'native_match':all(v['passed'] for v in hist.values())}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','old','meta'):p.add_argument(n,type=Path)
    for flag in ('native','followup','location','exceptions'):p.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.old,a.meta,native=a.native,followup=a.followup,location=a.location,exceptions=a.exceptions),
                     sort_keys=True,allow_nan=False))
