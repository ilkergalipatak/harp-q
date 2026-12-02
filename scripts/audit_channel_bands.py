"""Recompute development scores, selected ranges, operator errors and storage clocks without weights."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import INPUT,MANIFEST,load,read,scope
from audit_gate_table_dev import Q4
from audit_w2_first import BANK,evaluate,traffic
from harpq.anchor_residency import sizes
from harpq.b1_reader import cost,placement
from harpq.channel_bands import ARMS,BANDS,JOINT,LEAF,SCORE
from harpq.ffn_floor import NAMES,contrast
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import PROMPT_DEV
from harpq.qsmall import admission_limits
from harpq.ram_parents import sweep_measurements
from harpq.w4_activation import CATALOG
from sweep_channel_bands import PHYSICAL,specs
from sweep_channel_histories import TRACE,schedule

DISP='30e3d41d880230b3a68f698bf473fc6b7c3e9d3d138aa06553a107cadd947071'
BUILD='0122d278837f85f043d2fd2ac64b3609864d075ab0ae155fe29dd68628373ee4'
STORE=('78e24963e83438bc8278982d71c268d281fee1c8b64d256df07dc44cdf157628','cd5ce509bf30af1b4c5dbf85aa854d039385e80e58e3cae4dcc26b7d096971ac',
       '2fc4b93e4a1da990ea1325910fa1cf7d48b7f937f39730146f116368b5d18704','d28bcce50d5ec5213c73acd4bf47262a1dc776bcfee301f8aff4da6fd687cd90')
LAYOUT=('d1e1a5ed0872ac1aa5cb5b7f04b71001d6995c0f39a2464695e3dbc79d193391','596c86b97e3753cd86465ed2aa2298372da349e49a7fc0d7eadf8ac17e9b32a3',
        'c32d67a375e9c1fb5d98c4326492c2c5b2797a255572bdfc49a2edbbf9e71bd1','c010629f381e8413228ad0bbff70a02ca8927104abb44b2e599e6ab49ed7befb',
        'c691bf87622fa6b0a08d6e4a31c030ba525468730b1a1f790e0051b7d60c0172','cf03f13f230a0678441aa0c1550e88fb97d28641c85c21e5b46464de5146e9e6',
        'de5140cf200569cec7bae49f7977e5f9c6d1a940fa841e27bd8fd540930f7d7f','8b89f997b2c92657bf488c6d54c6e0321ff1b4fba95f1c3d8b5d3a9a44648fc6')
HIST=('c677b808217a8cd6cb462fee11856946963ee7e4269322fab00e69d6cc5309cd','e8289d3e0b4e36f34694912ec119d03a0f34a3bd4f07fc49bed25bc209adb803',
      '462ce2d73711569a7bc6809d16a0a6ecc2f43c4867d8b5d7fde4ff3de085947f','aada6d19d9b1c76b3fce92e465318e545c5b096dd4f2fdfc1a47f7c3b46dae0d',
      'f12fe24b57873d68c624bd305f107fa5aed92885f19bb14ad7ab40d63a047da9','28b57c882317ce9b91656c55ef265b30de04c892115eda34f43646c29a39dcd8',
      'f21ddada8bce901809b75f76dacbe482d31fe6b9ae5c1e01d1c617226cf5fb3c','78de9517f4b7bb5458eb3ed769f11d5eeb865ca1206ed8689c25aa21cad1e595')
ORDER=((4,False),(4,True),(2,True),(2,False),(2,False),(2,True),(4,True),(4,False))


def audit(a):
    p=a.root;meta=a.ext/'model-free';ix=read(meta/'manifest.json',MANIFEST)['matrices']
    ids=np.load(BytesIO(bound_bytes(meta/'dev.npy',PROMPT_DEV,65536)),allow_pickle=False)
    q4=read(a.floor/'q4.json',Q4);q=read(p/'score/result.json',SCORE);ph=read(p/'physical/result.json',PHYSICAL)
    d=read(p/'dispersion/result.json',DISP);cat=read(p/'bands/catalog.json',BANDS,2<<20);build=read(p/'bands/result.json',BUILD)
    bank=read(a.b1/'bank/manifest.json',BANK)['matrices']
    prev=read(a.w4/'tiers/result.json','8b9052df6cc34ec73f111b8145278b53a19d56ae99510081dd7041c5f105c2a9')
    for v in (q,ph,d):scope(v)
    seen={v['scope'] for v in (q,ph,d,build)}
    if (len(seen)!=4 or cat['source']!=BANK or build['catalog']!=BANDS or not 0<build['host_peak']<=4<<30 or
            q4['panel']!=PROMPT_DEV or sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()!=INPUT):raise ValueError('unbound run')
    def identical(path,key,pin,path2,key2,pin2):
        x,y=(load(z/(k+'.npz'),h,16<<20) for z,k,h in ((path,key,pin),(path2,key2,pin2)))
        if set(x)!=set(y) or any(not np.array_equal(x[k],y[k]) for k in x):raise ValueError('frozen logits changed')
    identical(p/'score','dense',q['pins']['dense'],a.w4/'tiers','wide8',prev['pins']['wide8'])
    identical(p/'score','scalar1024',q['pins']['scalar1024'],p/'dispersion','scalar1024',d['pins']['scalar1024'])
    modes=dict(base=0,fixed8=8,bands8=8,bands28=28,bands56=56,scalar1024=1024,all=112)
    if q['reference_bytes']!=prev['reference_bytes'] or set(q['pins'])!=set(ARMS):raise ValueError('unknown graph')
    for run in (q,d):
        if (run['inputs'],run['manifest'],run['fit'])!=(INPUT,MANIFEST,CATALOG):raise ValueError('wrong scoring inputs')
    losses={};tops={};arms={};ext=np.array(q4['rows'])
    for k in ARMS:
        losses[k],tops[k]=evaluate(p/'score',k,q['pins'][k],ids)
        if set(q['routes'][k])!=set(NAMES):raise ValueError('missing projection')
        ratios=[]
        for n in NAMES:
            g=q['routes'][k][n]
            if n.endswith('gate_proj') or (k=='dense' and n.endswith('up_proj')):
                if g!='diag':raise ValueError('wrong gate/up')
            elif n.endswith('up_proj'):
                if g[:2]!=[1 if k=='scalar1024' else 128,modes[k]] or not 0<=g[2]<=1.0000001:raise ValueError('bad route')
                ratios.append(g[2])
            elif g!='paired-'+k:raise ValueError('wrong down')
        l=losses[k];arms[k]=dict(ppl=float(np.exp(l[:,16:].mean())),vs_q4=contrast(l,ext),energy=float(np.mean(ratios)) if ratios else None)
    for k in ARMS:
        for baseline in ('fixed8','base','dense'):
            arms[k]['vs_'+baseline]=contrast(losses[k],losses[baseline])
    delta=abs(losses['dense']-losses['all'])[:,16:]
    if delta.max()>1e-3:raise ValueError('all-channel algebra mismatch')
    costs={n:cost(bank[n],'t',2 if n.endswith('gate_proj') else 1) if n in bank else sizes(m,4) for n,m in ix.items()}
    parent={}
    for gib in (2,4):
        gp,hp,_=admission_limits(gib);parent[gib]=traffic(costs,placement(costs,gp-(8<<20)-49152,hp-(8<<20)),True)
    data=load(p/'score/witness.npz',q['witness'],12<<20);op=load(p/'physical/outputs.npz',ph['output'],10<<20)
    dis=load(p/'dispersion/witness.npz',d['witness'],1<<20);counts=[];worst={k:[0.,0.] for k in ('up','dx','down')};nread=0
    if (ph['score'],ph['band'],ph['fit'],ph['bank'])!=(SCORE,BANDS,CATALOG,BANK):raise ValueError('wrong physical source')
    for i in range(32):
        key=f'L{i:02d}_';v=ph['layers'][str(i)];js=data[key+'ids'].tolist();name=f'model.layers.{i}.mlp.down_proj'
        if len(js)!=8 or js!=sorted(set(js)) or not 0<=js[0]<=js[-1]<112 or v['ids']!=js:raise ValueError('changed live route')
        calls=[(role,j,stage) for role,stages in [('up',[1]),('down',[1,2,3])] for j in js for stage in stages]
        if [c[:3] for c in v['child_calls']]!=[list(c) for c in calls]:raise ValueError('extra or missing child reads')
        for role,j,s,off,z,h in v['child_calls']:
            if (off,z)!=(j*LEAF,LEAF) or (role=='down' and cat['matrices'][name]['t'+str(s)][j]!=h):raise ValueError('wrong extent')
            nread+=z
        if (v['child_guest']!=32*LEAF or v['side_guest']!=4096 or
                v['parent_guest']!=sum(bank[name.replace('down_proj',r)]['sizes']['g0'] for r in ('down_proj','up_proj'))):
            raise ValueError('guest byte drift')
        for k in worst:
            x=data[key+k];y=op[key+k]
            if x.shape!=y.shape or not np.isfinite(y).all():raise ValueError('bad operator output')
            e=x.astype('f8')-y;rel=float(np.linalg.norm(e)/np.linalg.norm(x.astype('f8')))
            if rel>2e-5:raise ValueError('mismatched sparse projection')
            worst[k]=[max(worst[k][0],rel),max(worst[k][1],float(np.abs(e).max()))]
        c=dis[key+'touched']
        if c.shape!=(64,48) or c.dtype!='u1' or c.min()<8 or c.max()>112:raise ValueError('wrong fragmented route')
        counts.append(c)
    a.pack=meta;a.bank=a.b1/'bank';a.fit=a.w4/'fit';a.bands=p/'bands';a.physical=p/'physical/result.json'
    clock={};msby={};runs={}
    def storage(label,gib,pin,joint=False):
        a.gib=gib;a.joint=p/'bundles' if joint else None
        want=[[n,j,z,h] for n,j,z,_,h,*_ in specs(a)]
        v=read(p/label/'receipt.json',pin);times=sweep_measurements(v,want,gib,8)
        if v['scope'] in seen or any(s['guest']!=s['bytes'] for s in v['sweeps']):raise ValueError('reused worker or extra guest bytes')
        seen.add(v['scope']);runs[label]=dict(mean_ms=float(np.mean(times)),calls=v['sweeps'][0]['calls'],bytes=v['sweeps'][0]['bytes'])
        return times
    for label,gib,pin in zip('abcd',(4,2,2,4),STORE,strict=True):
        msby.setdefault(gib,[]).extend(storage('storage-'+label,gib,pin))
    def clocks(v):return dict(mean_ms=float(np.mean(v)),p95_ms=float(np.percentile(v,95)),min_ms=min(v))
    for g,ms in msby.items():clock[str(g)]=clocks(ms)
    extras=np.sum(np.stack(counts),axis=0,dtype='i8')*4*LEAF
    out=dict(arms=arms,parent_file_h2d=parent,q4_ppl=float(np.exp(ext[:,16:].mean())),checks=worst,
        all_max_nll=float(delta.max()),all_top_changes=int((tops['all'][:,16:]!=tops['dense'][:,16:]).sum()),
        selected_child_framed=nread,uniform8_wide_total=nread+parent[4][0],storage_clock=clock,storage_runs=runs,
        scalar_groups_per_layer=float(np.mean(counts)),scalar_wide_bytes=float(parent[4][0]+extras.mean()),
        scalar_groups_min=int(np.min(counts)),scalar_groups_max=int(np.max(counts)),
        quality_budget_pass=bool(arms['bands8']['vs_q4']['upper95_pct']<=1 and nread+parent[4][0]<=430000000
          and all(arms['bands8']['vs_'+b]['upper95_nll']<0 for b in ('base','fixed8'))))
    if a.layout:
        j=read(p/'joint-op/result.json','8b973ba5e674477da7409a897f9616628047412d94e2997e253e1e7087281cf4')
        jb=read(p/'bundles/result.json','e1f3c61e70bd5111dabf1906ff5823cd77bf8d358c25a8bea4dc56516e2f3ce9')
        scope(j);sc={j['scope'],jb['scope']}
        if sc&seen or len(sc)!=2 or j['joint']!=JOINT or jb['catalog']!=JOINT:raise ValueError('unbound joint run')
        seen.update(sc);jo=load(p/'joint-op/outputs.npz',j['output'],10<<20)
        if set(jo)!=set(op) or any(not np.array_equal(jo[k],op[k]) for k in op):raise ValueError('joint GPU output drift')
        joint=read(p/'bundles/catalog.json',JOINT,2<<20)
        if (joint['format'],joint['fit'],joint['down'])!=('HQCB-JOINT1',CATALOG,BANDS):raise ValueError('wrong bundle ancestry')
        for i in range(32):
            label=str(i);log=dict(j['layers'][label]);calls=log.pop('bundle_calls')
            if log!=ph['layers'][label] or calls!=[[k,k*4*LEAF,4*LEAF,joint['layers'][label][k][0]] for k in log['ids']]:
                raise ValueError('different joined extents or byte charge')
        by={};paired={}
        for i,(g,jt) in enumerate(ORDER):
            label='layout-'+str(i+1);v=storage(label,g,LAYOUT[i],jt)
            by.setdefault(f'{g}G-'+('joint' if jt else 'separate'),[]).extend(v)
        for g,pairs in [(4,((1,2),(8,7))),(2,((4,3),(5,6)))]:
            paired[str(g)]=[100*(runs[f'layout-{b}']['mean_ms']/runs[f'layout-{u}']['mean_ms']-1) for u,b in pairs]
        out['layout']={k:clocks(v) for k,v in by.items()};out['paired_mean_change_pct']=paired
    if a.histories:
        if not a.layout:raise ValueError('histories need layout provenance')
        a.trace=p/'trace';a.catalog=p/'bundles/catalog.json';t=read(a.trace/'result.json',TRACE);scope(t)
        if t['scope'] in seen or t['routes']['bands8']!=q['routes']['bands8']:raise ValueError('trace route drift')
        seen.add(t['scope']);identical(p/'score','bands8',q['pins']['bands8'],a.trace,'bands8',t['pins']['bands8'])
        w=load(a.trace/'witness.npz',t['witness'],12<<20)
        if any(not np.array_equal(w[k],v) for k,v in data.items()):raise ValueError('trace witness changed')
        arr=np.stack([w[f'L{i:02d}_routes'] for i in range(32)])
        if arr.shape!=(32,64,64,8) or arr.dtype!='u1' or arr.max()>=112 or not (arr[:,:,:,1:]>arr[:,:,:,:-1]).all():raise ValueError('invalid route IDs')
        hit=(arr[:,:,16:,:,None]==arr[:,:,15:63,None,:]).any(-1)
        out['immediate_repeat_pct']=float(100*hit.mean());vby={}
        for i,(g,jt) in enumerate(ORDER):
            a.gib=g;a.joint=p/'bundles' if jt else None;a.reverse=i>=4
            files,plans=schedule(a);r=read(p/f'history-{i+1}'/'receipt.json',HIST[i],4<<20)
            if (r['scope'] in seen or len(r['sweeps'])!=9 or r['plans']!=plans or r['files']!=[[n,j,z,h] for n,j,z,_,h,*_ in files]
                    or (r['host_gib'],r['lanes'],r['swap'],r['chunk'])!=(g,8,0,2<<20) or not 0<r['peak']<=g<<30
                    or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):raise ValueError('wrong multi-route worker')
            seen.add(r['scope']);times=[]
            for route,sw in zip(plans,r['sweeps'],strict=True):
                z=[files[n][2] for n in route];bill=sum(z)
                if (bill!=parent[g][0]+nread or sw['bytes']!=bill or sw['guest']!=bill or
                        sw['calls']!=sum((sz+(2<<20)-1)//(2<<20) for sz in z) or sw['ns']<=0):raise ValueError('short or extra multi-route reads')
                times.append(sw['ns']/1e6)
            vby.setdefault((g,jt),[]).append(times[:0:-1] if a.reverse else times[1:])
        result={}
        for g in (2,4):
            un,joined=(np.array(vby[g,k]) for k in (False,True));rat=100*(joined.mean(0)/un.mean(0)-1)
            result[str(g)]=dict(separate=clocks(un.flatten()),joint=clocks(joined.flatten()),paired_pct=rat.tolist(),
                wins=int((rat<0).sum()),run_wins=int((joined<un).sum()),mean_change_pct=float(100*(joined.mean()/un.mean()-1)))
        out['histories']=result
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','b1','w4','ext','floor'):p.add_argument(n,type=Path)
    p.add_argument('--layout',action='store_true');p.add_argument('--histories',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a),sort_keys=True,allow_nan=False))
