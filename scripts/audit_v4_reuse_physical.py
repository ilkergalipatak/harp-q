"""Cross-check direct I/O receipts and the full V4 dense graph against archived causal decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from audit_live_funded import check,GPU
from audit_ffn_floor import load,scope
from audit_v4_reuse import ARM,RECEIPTS
from harpq.channel_bands import LEAF
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.split_purchase import INPUT_C
from harpq.v4_residual_cache import capacity,extent_runs,replay
from harpq.w2_first import size
from sweep_v4_reuse import SCHEDULE

KERNEL='9d382ac60336838ec7d0d19093479a002467ec907c0a2314eefca897498e0519'
HOT='38afe58eef9b7b3519727e4a0eefa6774f4a9768adb9dd6b9852492ab71cafc1'


def stats(ns):
    q=np.array(ns)/1e6
    return [float(q.mean()),float(np.quantile(q,.95))]


def expected_parents(g,n):
    out=[]
    for i in range(32):
        key=f'model.layers.{i}.mlp.'
        if i<n or g==2 and i>=11:
            out.extend((key+'gate_proj',k,112*size(4096,k)) for k in ('g0','t1'))
        if g==2:
            if i:out.append((key+'up_proj','g0',112*size(4096,'g0')))
            out.append((key+'down_proj','g0',32*size(14336,'g0')))
    return out


def io(d,plan,seen):
    summary={};baseline={};identity={}
    for wave in ('a','b'):
        for g in (2,4):
            for n,mode in ((0,'fixed'),(2,'fixed'),(2,'last'),(8,'fixed'),(8,'last')):
                o=json.loads((d/f'reuse-io/{wave}-{g}-{n}-{mode}.json').read_text())
                check(o['scope'] not in seen and o['scope'].startswith('run-') and o['host_gib']==g
                      and o['events']['oom']==o['events']['oom_kill']=='0' and o['swap']==0
                      and 0<o['peak']<=g<<30 and o['lanes']==8 and o['chunk']==2<<20,'storage envelope')
                seen.add(o['scope']);ts=[];bills=[];parents=expected_parents(g,n)
                it=list(replay(plan['row'][:22],n,mode,plan[f'hot{n}'],with_misses=True))[15:]
                for (r,ids,s) in zip(it,o['plans'],o['sweeps'],strict=True):
                    files=[o['files'][j] for j in ids]
                    optional=[(f'L{i:02d}',j,h*LEAF) for i,m in enumerate(r['misses']) for j,h in extent_runs(m,i)]
                    check([tuple(f[:3]) for f in files]==parents+optional,'incorrect actual miss/donor set')
                    for name,j,sz,h in files:
                        check(identity.setdefault((name,j,sz),h)==h and len(h)==64,'different file')
                    nb=sum(f[2] for f in files);calls=sum((f[2]+(2<<20)-1)//(2<<20) for f in files)
                    check(s['bytes']==s['guest']==nb and s['calls']==calls and s['ns']>0,'wrong physical charge')
                    bills.append(nb);ts.append(s['ns'])
                avg=np.array(stats(ts[1:]))
                if not n:baseline[wave,g]=avg
                summary[f'{wave}-{g}-{n}-{mode}']=dict(ms=avg.tolist(),mean_bytes=float(np.mean(bills[1:])),
                                reduction=(1-avg/baseline[wave,g]).tolist(),fastest_ms=min(ts[1:])/1e6)
    return summary


def live(d,prior,plan,seen,oracle=None,label='live'):
    old=prior/'split-confirm/result.json'
    check(sha256_file(old)==RECEIPTS['confirm'][0] and sha256_file(prior/'panel/inputs.i64')==INPUT_C,'C panel identity')
    ids=np.fromfile(prior/'panel/inputs.i64','<i8')[:64]
    pin=json.loads(old.read_text())['pins'][ARM]
    ref=load(prior/f'split-confirm/{ARM}.npz',pin,16<<20)
    rows={};ctrl={};summary={}
    for g in (4,2):
        for on in (0,1):
            path=d/f'reuse-{label}-{g}-{on}/data';o=json.loads((path/'result.json').read_text())
            check(o['scope'].startswith('run-') and o['scope'] not in seen and o['gib']==g and o['cache']==on
                  and o['gpu']==GPU and o['kernel']==KERNEL and o['bank']==VBANK and o['hot']==HOT
                  and o['ids']==sha256(ids[:22].tobytes()).hexdigest(),'live identity')
            seen.add(o['scope']);verify_admission(GPU,o['idle'])
            ev=dict(v.split() for v in o['events'].splitlines())
            check(ev['oom']==ev['oom_kill']=='0' and 0<o['host_peak']<=g<<30 and 0<o['reserved']<=o['cap']==1728<<20
                  and o['pool']=={'gpu':1027604480,'ram':2084683776 if g==4 else 369793536}
                  and o['frame_bytes']==on*1791*LEAF and o['index_bytes']<=65536,'live envelope')
            sp=path/'scores.npy';check(sha256_file(sp)==o['scores'],'live scores')
            z=np.load(sp,allow_pickle=False);check(z.shape==(22,32000) and z.dtype==np.float32 and np.isfinite(z).all(),'logits')
            v=z.astype('f8');mx=v.max(1);lz=mx+np.log(np.exp(v-mx[:,None]).sum(1));tgt=ids[1:23]
            err=np.abs(lz-v[np.arange(22),tgt]-(ref['lz'][0,:22]-ref['known'][0,:22]))
            n=8 if on else 0;hot=plan[f'hot{n}'];resident=np.zeros(hot.shape,bool)
            paid_diffs=ordered=0;bill=[];hb=[];ns=[];parent_bytes=[];hits=[];h2d=[]
            check(len(o['steps'])==len(o['traces'])==22,'horizon')
            for pos,(step,groups) in enumerate(zip(o['steps'],o['traces'],strict=True)):
                check(len(groups)==64,'incomplete layers');charged=hit_count=payload=0
                for ix,(i,role,rank,h,rd,copy,tags,fault) in enumerate(groups):
                    up=ix%2==0;pk=plan['row'][pos,i];target=pk[:20] if up else pk[20:]
                    check(ix//2==i and role==('up' if up else 'down') and not fault and
                          len(set(rank))==len(target)==len(rank) and min(rank)>=0 and max(rank)<112,'route geometry')
                    paid_diffs+=int(set(rank)!=set(target) or (not up and set(rank[:12])!=set(target[:12])))
                    ordered+=int(list(rank)!=target.tolist())
                    keys=3*(112*i+np.array(rank))+int(not up)
                    if not up:keys=np.r_[keys,keys[:12]+1]
                    check(h==resident[keys].sum() and rd==(len(keys)-h)*LEAF and
                          copy==len(keys)*(34*4096) and tags==448,'cache hit, direct or H2D bill')
                    resident[keys]=hot[keys]
                    hit_count+=h;charged+=rd;payload+=copy+tags
                calls=(32 if g==4 else 11) if pos else 0
                check(step['gate_calls']==calls and step['valid']==resident.sum() and
                      step['proc']>=charged+step['parents'][0]+8192 and step['ns']>0,'incomplete step')
                if pos and step['parents'][0]!=(0 if g==4 else 1752498176):raise ValueError('parent funding drift')
                if pos>=16:
                    check(step['proc']==charged+step['parents'][0]+8192,'unexplained measured guest traffic')
                    bill.append(step['proc']);ns.append(step['ns']);hb.append(charged);hits.append(hit_count)
                    parent_bytes.append(step['parents'][0]);h2d.append(payload+step['parents'][1]+8192+calls*14336*4)
            ms=np.array(stats(ns))
            if not on:ctrl[g]=ms
            rows[g,on]=(o['scores'],[r[:3] for group in o['traces'] for r in group])
            vrel=(None if oracle is None else float(np.max(np.linalg.norm(v-oracle,axis=1)/np.linalg.norm(oracle,axis=1))))
            gre=np.array_equal(z.argmax(1),ref['top'][0,:22])
            summary[f'{g}-{on}']=dict(ms=ms.tolist(),reduction=(1-ms/ctrl[g]).tolist(),hits=hits,
                mean_optional=float(np.mean(hb)),mean_guest=float(np.mean(bill)),mean_parent=float(np.mean(parent_bytes)),
                h2d=sorted(set(h2d)),changed_sets=paid_diffs,changed_orders=ordered,top_matches=bool(gre),
                max_abs_nll=float(err.max()),max_rel_logits=vrel,host_peak=o['host_peak'],reserved=o['reserved'],
                functional=bool(gre and paid_diffs==0 and err.max()<.03 and (vrel is None or vrel<.005)))
        check(rows[g,1]==rows[g,0],'per-budget cache changed live outputs')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--live',action='store_true');p.add_argument('--repeat',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args();seen=set()
    path=a.root/'reuse-plan.npz';check(sha256_file(path)==SCHEDULE,'miss schedule')
    with np.load(path,allow_pickle=False) as p:
        doc={'io':io(a.root,p,seen)}
        if a.live:
            oracle=None
            if (a.root/'reuse-gold/result.json').exists():
                check(sha256_file(a.root/'reuse-gold/result.json')=='cbec6e15558edded2711645bed1d922b8dd7161771a0be92d3d58fc6bb0665b7','dense release receipt')
                r=json.loads((a.root/'reuse-gold/result.json').read_text())
                scope(r);check(r['scope'] not in seen,'reused oracle scope');seen.add(r['scope'])
                check(r['inputs']==INPUT_C and r['vbank']==VBANK and r['pins']=={ARM:'71b4c3053ff773c951b18c1e033ea4cd96e30a5d705a69e19bc5234f54d9d250'}
                      and sha256_file(a.root/'reuse-gold/prefix.npy')==r['raw_prefix'],'wrong dense prefix')
                oracle=np.load(a.root/'reuse-gold/prefix.npy',allow_pickle=False)
                check(oracle.shape==(22,32000) and oracle.dtype==np.float32 and np.isfinite(oracle).all(),'oracle shape')
            doc['live']=live(a.root,a.prior,p,seen,oracle)
            doc['joint_pass']=all(v['functional'] and (k.endswith('-0') or min(v['reduction'])>=.1)
                                  for k,v in doc['live'].items())
            if a.repeat:
                check(oracle is not None,'release replay requires raw dense oracle')
                doc['repeat']=live(a.root,a.prior,p,seen,oracle,'repeat')
                for k,cell in doc['repeat'].items():
                    g,b=k.split('-')
                    old,new=[json.loads((a.root/f'reuse-{label}-{g}-{b}/data/result.json').read_text()) for label in ('live','repeat')]
                    check(old['scores']==new['scores'] and old['traces']==new['traces'],'release repeat changed graph')
                    doc['joint_pass'] &= cell['functional'] and (b=='0' or min(cell['reduction'])>=.1)
    raw=json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
