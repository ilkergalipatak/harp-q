"""Model-free audit of matched bytes, disjoint inputs, local errors and actual language scores."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,read,scope,load
from audit_ffn_floor_followup import QUALITY
from audit_gate_table_dev import Q4
from audit_w2_first import BANK,KERNEL,CORRECT,evaluate,traffic
from audit_qcompact import LIB
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.mistral_gate_history import spans
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import SHARDS
from harpq.physical_cohort import PROMPT_DEV
from harpq.qsmall import admission_limits
from harpq.w4_activation import CATALOG,FIT,TIERS,compact_floors,distinct_windows,replacement,tier_mode

ARM=('old','uniform','diag','block')
GRAM='a2819d075c121f5d2a3fca529c0e0a590c77d75f299998830ce49e7fcd666e3d'
KFIT='3edadf598542e059046be5c2dae52989308815d9fe1ce81f4e307da2263581cd'
SIDE='1a07f56b8c3ec0fa3dbb9384c54138fb9800927d16bb0a53cd19f2e5f4ffd4e2'
GATE='64608ec3204be40ebce8d2a46d2b06c22fdbf3bc573f08b1b94671d403e7a1c0'
SCORE='66885bc1228179bfcad2deadda621e701a81ec902028566a1dd548aa26fde003'
ROLES='f6260b5710cef43b2419e4bf95a04c327136fb36f4ad28f134c1b02893db456b'
TIER_RESULT='8b9052df6cc34ec73f111b8145278b53a19d56ae99510081dd7041c5f105c2a9'
def array(p,h):return np.load(BytesIO(bound_bytes(p,h,65536)),allow_pickle=False)

def audit(root,old,b,ext,roles=False,tiers=False):
    meta=ext/'model-free';ix=read(meta/'manifest.json',MANIFEST)['matrices']
    dev=array(meta/'dev.npy',PROMPT_DEV);pan=root/'panel'
    seal=read(pan/'seal.json','620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1')
    devseal=read(pan/'dev-seal.json','9edcb2e4e0bd663e839cc819c7bba6de658046903a9302b2457c0ec4f4be7757')
    occupied=set();allrows=[]
    for k,pin,rows,starts in [('fit',FIT,array(pan/'fit.npy',FIT),seal['panels']['fit']['starts']),
            ('gate',GATE,array(pan/'gate.npy',GATE),seal['panels']['gate']['starts']),('dev',PROMPT_DEV,dev,devseal['starts'])]:
        if (rows.shape!=((32 if k=='fit' else 64),65) or len(starts)!=len(rows) or
            (devseal['panel'] if k=='dev' else seal['panels'][k]['ids'])!=pin):raise ValueError('wrong panel')
        for start in starts:
            loc=set(range(start,start+65))
            if occupied&loc:raise ValueError('overlapping corpus intervals')
            occupied.update(loc)
        for prior in allrows:distinct_windows(prior,rows)
        allrows.append(rows)
    if (seal['source']!=TRAIN_SHA or devseal['source']!=TRAIN_SHA or sha256(dev[:,:64].astype('<i8').tobytes()).hexdigest()!=INPUT):
        raise ValueError('wrong source or input IDs')
    grams=read(root/'gram/result.json',GRAM);fit=read(root/'fit/manifest.json',CATALOG)
    built=read(root/'fit/result.json','2dccb205e95cb9c96345612b1aacf2f0c09280392b3b1aa1460e2db5f3e514f1')
    q=read(root/'score/result.json',SCORE);det=read(root/'probe/result.json','e98e6a29ee6a56a4aedf3fbacb0d92f29f1a5d57f8df85c1de1c9d7a47b870c7')
    nr=read(root/'native-0-4/result.json','24f80f35349e26f5983f62d0881e5a27d56948c9b2bef793ff42375c5d2a6067')
    scopes=[grams,built,q,det,nr];bank=read(b/'bank/manifest.json',BANK)['matrices'];vs=fit['matrices']
    new=replacement(bank,vs,'block')
    if ((grams['fit'],grams['inputs'],grams['shards'])!=(FIT,2048,{k:h for k,(_,h) in SHARDS.items()}) or set(grams['grams'])!=set(NAMES) or
        (fit['base'],fit['side'],fit['gram'],fit['kernel'],fit['format'],built['manifest'])!=(BANK,SIDE,GRAM,KFIT,'B1-T1-ACT-1',CATALOG) or
        (q['fit'],q['inputs'],q['manifest'])!=(CATALOG,INPUT,MANIFEST) or (det['fit'],det['gate'],det['catalog'])!=(FIT,GATE,CATALOG)):
        raise ValueError('unbound fit or scorer')
    bill={n:vs[n]['size']*4+bank[n]['sizes']['g0']+4096*n.endswith('.down_proj') if n in new else sum(m['size']) for n,m in ix.items()}
    if (q['routes']!={a:{n:2 for n in NAMES} for a in ARM} or set(q['pins'])!=set(ARM) or q['reference_bytes']!=bill
            or det['files']!={n:bill[n] for n in NAMES}):raise ValueError('wrong matrices or reads')
    costs={n:cost(new[n],'t',2) if n in new else sizes(m,4) for n,m in ix.items()};ffn=sum(costs[n][0] for n in NAMES)+131072
    if ffn!=3150053376:raise ValueError('unequal candidate budget')
    data=read(root/'probe/data.json',det['data'],8<<20);local={};counts=np.zeros(4,'i8')
    if set(data)!=set(NAMES):raise ValueError('incomplete calibration probe')
    for k,num in [('fit',32),('gate',64)]:
        vals={arm:[] for arm in ARM}
        for n in NAMES:
            z=data[n][k];m=vs[n];den=np.asarray(z['den'])
            if den.shape!=(num,) or min(den)<=0 or not np.isfinite(den).all():raise ValueError('bad teacher norm')
            if k=='fit':
                h=np.asarray(m['groups']);l=np.asarray(m['loss'])
                if h.shape!=(4,) or h.min()<0 or h.sum()!=np.prod(m['shape'])//128 or l.shape!=(5,) or not np.isfinite(l).all() or l.min()<=0 or l[-1]>min(l[:-1])*1.00001:
                    raise ValueError('bad empirical selection')
                counts+=h
            for arm,j in zip(ARM,(0,1,2,4),strict=True):
                p,actual=z[arm];a=np.asarray(actual)
                if a.shape!=(num,) or not np.isfinite(a).all() or a.min()<0 or not 0<p<float('inf') or (k=='fit' and abs(p/m['loss'][j]-1)>.0001):
                    raise ValueError('real output probe does not reproduce fit')
                vals[arm].append([p/den.mean(),a.sum()/den.sum()])
        local[k]={a:np.mean(v,axis=0).tolist() for a,v in vals.items()}
    prev=read(b/'split/result.json','908b1de6e1706e363cbb6b7a1e317c4f36b06ab1b84b7bb82b41bb8ef6478834')
    def identical(left,lk,lp,right,rk,rp):
        u,v=(load(p/(k+'.npz'),h,16<<20) for p,k,h in ((left,lk,lp),(right,rk,rp)))
        if set(u)!=set(v) or any(not np.array_equal(u[k],v[k]) for k in u):raise ValueError('frozen control changed')
    identical(root/'score','old',q['pins']['old'],b/'split','t4-down',prev['pins']['t4-down'])
    prev4=read(old/'quality-run/result.json',QUALITY);stock=evaluate(old/'quality-run','full',prev4['pins']['full'],dev)[0]
    q4=read(old/'q4.json',Q4)
    if q4['panel']!=PROMPT_DEV:raise ValueError('wrong Q4 control')
    extloss=np.array(q4['rows']);scores={};tops={}
    for arm in ARM:scores[arm],tops[arm]=evaluate(root/'score',arm,q['pins'][arm],dev)
    arms={k:dict(ppl=float(np.exp(v[:,16:].mean())),vs_uniform=contrast(v,scores['uniform']),vs_old=contrast(v,scores['old']),
                 vs_q4=contrast(v,extloss),vs_stock=contrast(v,stock)) for k,v in scores.items()}
    gc,rc,cap=admission_limits(4);slots=placement(costs,gc-(8<<20)-49152,rc-(8<<20));steps=nr['steps']
    if ((nr['arm'],nr['row'],nr['gib'],nr['inputs'],nr['manifest'],nr['bank'],nr['replacement'],nr['side'],nr['kernel'],nr['b1'],nr['correction'])!=
            ('t4',0,4,INPUT,MANIFEST,BANK,CATALOG,SIDE,LIB,KERNEL,CORRECT) or not 0<nr['gpu_peak']<=cap or nr['embedding_bytes']!=64*8192
            or nr['slots']!={k:list(v) for k,v in slots.items()} or [v[:4] for v in steps]!=[[i,j,*traffic(costs,slots,bool(i))] for i,j in spans()]
            or nr['pages']!=[[131072,49152,32*(i+1),32] for i in range(49)] or any(len(v)!=5 or v[4]<=0 for v in steps)):raise ValueError('native geometry or reads')
    z=np.load(BytesIO(bound_bytes(root/'native-0-4/scores.npy',nr['output'],9<<20)),allow_pickle=False)
    if z.shape!=(64,32000) or z.dtype!='f4' or not np.isfinite(z).all():raise ValueError('wrong native logits')
    err=abs(token_losses(z[None],dev[:1,1:])[0,16:]-scores['block'][0,16:]);moves=int((z.argmax(1)[16:]!=tops['block'][0,16:]).sum())
    clock=np.array([v[4] for v in steps[3:]])/1e6
    if len(clock)!=46:raise ValueError('comparison clock')
    historical=read(ext/'result.json','e32f04d932a02f4b417cb9117d5943eae029e49e9e3c4a0f37c69e9fbbf9a797')['cells']['r0-4Q']['clock']
    link=bound_bytes(ext/'link.csv','3c8e981d6787286c0dd3d164004757c6a06449b7aaa3d7d099dcf363edc5da2c',2048)
    if b', 4, 16, 4, 16,' not in link:raise ValueError('different link')
    readwarm,h2d=traffic(costs,slots,True);rate=16e9*16*128/130/8
    result=dict(arms=arms,stock_ppl=float(np.exp(stock[:,16:].mean())),q4_ppl=float(np.exp(extloss[:,16:].mean())),
        ffn_framed_with_pages=ffn,counts=counts.tolist(),local=local,native=dict(max_nll=float(err.max()),mean_nll=float(err.mean()),
        moves=moves,match=bool(moves==0 and err.max()<=.15 and err.mean()<=.03),warm_file_h2d=[readwarm,h2d],mean_ms=float(clock.mean()),
        p95_ms=float(np.percentile(clock,95)),historical_q4_ms=historical['mean_ms'],ideal_link_ms=h2d/rate*1000,
        avoid_at_least_bytes=int(np.ceil(h2d-historical['mean_ms']*rate/1000)),gpu_peak=nr['gpu_peak'],host_peak=nr['host_peak']),
        quality_pass=arms['block']['vs_uniform']['upper95_nll']<0 and arms['block']['vs_q4']['upper95_pct']<=1)
    if roles:
        post=read(root/'roles/result.json',ROLES);scopes.append(post);roleout={}
        keys=['diag','orig',*(f'{p}-{k}' for p in ('restore','keep') for k in ('gate','up','down'))]
        if ((post['inputs'],post['manifest'],post['fit'])!=(INPUT,MANIFEST,CATALOG) or set(post['pins'])!=set(keys) or set(post['routes'])!=set(keys)
                or post['reference_bytes']!={n:v+(int(np.prod(ix[n]['shape']))*2 if n in new else 0) for n,v in bill.items()}):raise ValueError('role graph')
        identical(root/'score','diag',q['pins']['diag'],root/'roles','diag',post['pins']['diag'])
        for k in keys:
            modes={n:('orig' if k=='orig' or (k.startswith('restore-') and n.endswith(k[8:]+'_proj')) or
                     (k.startswith('keep-') and not n.endswith(k[5:]+'_proj')) else 'diag') for n in NAMES}
            if post['routes'][k]!=modes:raise ValueError('wrong restored projections')
            v=evaluate(root/'roles',k,post['pins'][k],dev)[0]
            roleout[k]=dict(ppl=float(np.exp(v[:,16:].mean())),vs_diag=contrast(v,scores['diag']),vs_q4=contrast(v,extloss),
                effective_ffn_bytes=sum(int(np.prod(ix[n]['shape']))*2 if mode=='orig' else costs[n][0]+4096*n.endswith('.down_proj') for n,mode in modes.items()))
        result['roles']=roleout
    if tiers:
        post=read(root/'tiers/result.json',TIER_RESULT);scopes.append(post)
        modes={'g2':1,'diag':2,'t4':2,'t6':3,'t8':4};items={};wide={}
        if ((post['inputs'],post['manifest'],post['fit'])!=(INPUT,MANIFEST,CATALOG) or set(post['pins'])!=set(TIERS)
            or set(post['routes'])!=set(TIERS) or post['reference_bytes']!={n:(cost(bank[n],'t',4)[0]+4096 if n.endswith('.down_proj')
            else cost(bank[n],'t',2)[0]) if n in new else sum(m['size']) for n,m in ix.items()}):raise ValueError('tier reads')
        for k in TIERS:
            route={n:tier_mode(k,n) for n in NAMES}
            if post['routes'][k]!=route:raise ValueError('wrong donor or chain')
            mixed={n:cost(bank[n],'t',modes[route[n]]) if n in route else sizes(m,4) for n,m in ix.items()}
            price=sum(mixed[n][0]+4096*n.endswith('.down_proj') for n in route)
            payload=sum(z[1] for z in mixed.values());screen={}
            for gib in (2,4):
                gc,rc,_=admission_limits(gib);gp=gc-(8<<20)-49152;hp=rc-(8<<20)
                hd,io=compact_floors(payload,gp,hp)
                actual_plan=placement(mixed,gp,hp);fr,tx=traffic(mixed,actual_plan,True)
                if hd>tx or io>fr:raise ValueError('inconsistent compact floor and placement')
                screen[str(gib)]=dict(min_h2d=hd,min_guest=io,min_link_ms=1000*hd/rate,
                                      planned_framed=fr,planned_h2d=tx)
            l=evaluate(root/'tiers',k,post['pins'][k],dev)[0];wide[k]=l
            items[k]=dict(ffn_framed=price,budget_ok=price<=ffn,ppl=float(np.exp(l[:,16:].mean())),screen=screen,
                          vs_q4=contrast(l,extloss),vs_wide4=contrast(l,wide['wide4']),vs_diag=contrast(l,scores['diag']))
        result['tiers']=items
    for s in scopes:scope(s)
    if len({s['scope'] for s in scopes})!=len(scopes):raise ValueError('shared worker scope')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','old','previous','ext'):p.add_argument(n,type=Path)
    p.add_argument('--roles',action='store_true');p.add_argument('--tiers',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.old,a.previous,a.ext,a.roles,a.tiers),sort_keys=True,allow_nan=False))
