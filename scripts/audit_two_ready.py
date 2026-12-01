"""Verify the live two-request protocol, no duplicated mandatory I/O, and unchanged scores."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_micro_teacher import archive,check_queue,ledger,position_queue,read,require,verify_scope
from audit_micro_wire import GPU,MAP,MANIFEST,FIT,verify_admission
from harpq.lazy_experts import bound_bytes
from harpq.qsmall import admission_limits
from harpq.two_ready import Lanes,encode_pair,event_clock,mandatory_tables,pair_reference,require_qualification,schedule


def admit_delayed_clock(root,down,path,pin):
    from harpq.mc1_late_clock import QUAL,RECEIPTS
    expected=down/'two-ready-mid-v1/late-v1'
    require(path==expected/'verified.json' and pin==QUAL)
    prior=read(path,QUAL)
    require(prior['advance'] and prior==report(root,expected,RECEIPTS,mc1_down=down,delayed=True))


def admit_mixed_clock(root,down,path,pin):
    expected=down/'two-ready-mid-v1/mixed-qual-v1'
    require(path==expected/'verified.json')
    prior=read(path,pin)
    require(prior['advance'] and prior['physical_exact'] and prior['clock'] is False and
            prior==report(root,expected,prior['ledger'],mc1_down=down,delayed=True,mixed=True))


def report(root,study,pin,gate=None,systems_history=None,mc1_down=None,delayed=False,mixed=False):
    clock=gate is not None
    horizon=4 if mc1_down else 16
    if mixed:
        from harpq.mc1_mixed_position import MixedPosition,SCREEN as MIXED_SCREEN,check_layers
        require(delayed and mc1_down)
        proposed=read(study/'mixed-screen.json',MIXED_SCREEN)['tapes']
    if delayed:
        from harpq.mc1_delayed import LateLanes,SCREEN,compare_bills,verify
        require(mc1_down)
        forecast=read(mc1_down/'two-ready-mid-v1/delay-screen.json',SCREEN)
        require(forecast['advance'])
    if mc1_down:
        from harpq.down_generation import FUSED,PACK,check_lane_calls,paired_controls,reuse_result
        require((not clock or delayed) and systems_history is None)
        old,ref,inputs,history=paired_controls(root,mc1_down)
    else:old,ref,inputs,history=pair_reference(root,systems_history)
    if clock and mixed:
        admit_mixed_clock(root,mc1_down,mc1_down/'two-ready-mid-v1/mixed-qual-v1/verified.json',gate)
    elif clock and delayed:
        admit_delayed_clock(root,mc1_down,mc1_down/'two-ready-mid-v1/late-v1/verified.json',gate)
    elif clock:
        qual=root/('two-ready-systems-v1' if systems_history else 'two-ready-v2')
        require_qualification(read(qual/'result.json',gate),prior=history)
    prior=ledger(old/'receipts.sha256',ref['ledger'])
    receipts=ledger(study/'receipts.sha256',pin);jobs=schedule(clock or mixed)
    tags=[f'g{g}-p{j}-{p}' for j,(g,p,_) in enumerate(jobs)]
    require(set(receipts)=={t+'/'+s+'.json' for t in tags for s in ('scope-start','scope-end','stream','result')})
    keys=['wiki','play']
    periods={};previous=0;seen=set()
    for (g,policy,rev),tag in zip(jobs,tags,strict=True):
        d=study/tag;order=keys[::-1] if rev else keys;raw=[inputs[k] for k in order];wire=encode_pair(raw)
        start,stop,w=[read(d/(s+'.json'),receipts[tag+'/'+s+'.json']) for s in ('scope-start','scope-end','stream')]
        require(verify_scope(start,stop,g,previous,seen)=='finished' and stop['peak']<=g<<30 and
                start['begin']<=w['launch']<=w['events'][0][1]<=w['events'][-1][1]<=stop['end'])
        previous=stop['end'];seen.add(stop['scope'])
        tm=verify(w,wire,policy,mixed=mixed) if delayed else event_clock(wire,w['events'],policy,w['launch'],horizon=horizon)
        require(w['scores']==tm and w['rc']==0 and w['request']==wire)
        if delayed and clock:
            from harpq.mc1_late_clock import timing
            tm=dict(tm,**timing(w,wire,policy,mixed=mixed))
        r=json.loads(bound_bytes(d/'result.json',receipts[tag+'/result.json'],3<<20));verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['fit'],r['policy'],r['threads'])==(GPU,MANIFEST,MAP,FIT,policy,8)
                and r['scope']==stop['scope'] and 0<r['host_peak']<=stop['peak'] and
                0<r['torch_peak']<=r['gpu_cap']==admission_limits(g)[2] and r['tokens']==tm['tokens'])
        ranks=[];exact=[];errors=[];cold=None
        for i,k in enumerate(order):
            pt=f'g{g}-physical-{k}';a=read(old/pt/'result.json',prior[pt+'/result.json']);own=a['panels']['own']
            if mc1_down:
                require(r.get('mc1')==dict(pack=PACK,kernel=FUSED) and r['lane_rms'] and
                        all(r['mc1'][k]==a['mc1'][k] for k in ('pack','kernel')))
            else:require('mc1' not in r)
            require(all(r[n]==a[m] for n,m in [('pool','pool'),('package','package'),('kernel','kernel'),
                          ('leaf','leaf_queue_kernel'),('shared','shared_gpu'),('index','index')]))
            if cold is None:cold=own['prefill']['base_history']
            else:require(cold==own['prefill']['base_history'])
            tokens=r['tokens'][i];orig=ref['periods'][pt]['tokens']
            y,p=archive(old/pt/'own.npz',own['archive'],15+len(orig))
            x,c=archive(d/f'lane{i}.npz',r['archives'][i],15+len(tokens))
            require(x[15:].argmax(1).tolist()==tokens);ranks.append(c)
            same_scores=np.array_equal(x.view('u4'),y.view('u4'));same_ranks=np.array_equal(c,p)
            exact.append(bool(same_scores and same_ranks and tokens==orig))
            common=next((z+16 for z,(u,v) in enumerate(zip(tokens,orig)) if u!=v),min(len(x),len(y)))
            errors.append(dict(score_diff=int(np.count_nonzero(x[:common].view('u4')!=y[:common].view('u4'))),
                               rank_diff=int(np.count_nonzero(c[:common]!=p[:common])),common=common,
                               max_abs=float(np.max(np.abs(x[:common]-y[:common])))))
        warm,sources=mandatory_tables(cold,*admission_limits(g)[:2]);require(len(cold)==224)
        m=(MixedPosition(raw[0]) if mixed else LateLanes(raw[0])) if delayed else Lanes(raw,horizon=horizon)
        measured=[]
        total=[0,0];base_sum=[0,0];optional=0;embedding=0;guest=0;calls=0
        for j,step in enumerate(r['steps']):
            if delayed and m.prompts[1] is None and len(m.tokens[0])==2:m.admit(raw[1])
            ready=m.next(policy);lanes=step['lanes'];ids=step['inputs']
            require(ready and ready==list(zip(lanes,ids,strict=True)) and step['row']==sum(map(len,ids))*8192 and
                    step['base']==(warm if j else cold) and step['sources']==(sources if j else ['disk']*224))
            if mixed and len(lanes)==2:
                check_layers(step['attention_lengths'],list(map(len,ids)),step['kv'])
            else:require('attention_lengths' not in step)
            if mixed:measured.append([[i,len(s),end-len(s),end] for i,s,end in zip(lanes,ids,step['kv'],strict=True)])
            b=list(map(sum,zip(*[v[2:] for v in step['base']])));p=0
            if mc1_down:calls+=check_lane_calls(step['mc1_calls'],len(lanes))
            for lane,ids_lane,t,q,kv in zip(lanes,ids,step['emitted'],step['queues'],step['kv'],strict=True):
                count=len(ids_lane);begin=0 if not m.tokens[lane] else 15+len(m.tokens[lane])
                for z in range(count):
                    p+=check_queue(ranks[lane][begin+z],position_queue(q,32,count,z))[0]
                require(t==r['tokens'][lane][len(m.tokens[lane])]);m.accept(lane,t)
                require(kv==15+len(m.tokens[lane]))
            f=b[0]+p+step['row'];require(step['guest']>=f)
            guest+=step['guest'];optional+=p;embedding+=step['row']
            for i in range(2):base_sum[i]+=b[i];total[i]+=b[i]+p+step['row']
        require(not m.next(policy) and m.tokens==r['tokens'])
        probes=r.get('norm_probe',[]);first=None
        if r.get('lane_rms') and not clock and not delayed and policy=='paired':
            names=[f'model.layers.{i}.{n}' for i in range(32) for n in ('input_layernorm','post_attention_layernorm')]
            require([v[0] for v in probes]==names+['model.norm'] and all(0<=v[1]<=8192 and v[2]>=0 for v in probes))
            first=next((v for v in probes if v[1]),None)
        else:require(probes==[])
        if clock:require(r.get('lane_rms') is True)
        periods[tag]=dict(order=order,tokens=sum(map(len,m.tokens)),exact=exact,errors=errors,
            first_norm_difference=first,changed_norms=sum(v[1]>0 for v in probes),
            traversals=len(r['steps']),file_h2d=total,mandatory=base_sum,optional=optional,embedding=embedding,
            guest=guest,torch_peak=r['torch_peak'],host_peak=stop['peak'],
            timing={k:v for k,v in tm.items() if k!='tokens'} if clock else None)
        if mc1_down:periods[tag]['mc1_projections']=calls
        if mixed:
            periods[tag]['geometry']=measured
            if policy=='paired':
                expected=proposed[tag]
                require((measured,total,optional,embedding)==(expected['geometry'],expected['file_h2d'],
                        expected['private_refinement_page_bytes'],expected['row_bytes']))
    passed=all(all(v['exact']) for v in periods.values())
    if mixed and not clock:
        reuse={}
        for g in (2,4):
            for order in (keys,keys[::-1]):
                arms=[next(v for k,v in periods.items() if k.startswith(f'g{g}-') and k.endswith('-'+p)
                           and v['order']==order) for p in ('serial','paired')]
                reuse[f'{g}-{order[0]}']=compare_bills(*arms,forecast['caps'][str(g)]['offsets'])
        return dict(ledger=pin,screen=MIXED_SCREEN,prior=history,pack=PACK,fused=FUSED,clock=False,
                    release_after=2,horizon=4,physical_exact=passed,periods=periods,reuse=reuse,
                    advance=passed and all(v['advance'] for v in reuse.values()))
    if delayed and clock:
        from harpq.mc1_late_clock import gate as clock_gate
        caps={}
        for g in (2,4):
            pairs=[];traffic=[]
            for order in (keys,keys[::-1]):
                rows=[next(v for k,v in periods.items() if k.startswith(f'g{g}-') and
                           k.endswith('-'+p) and v['order']==order) for p in ('serial','paired')]
                traffic.append(compare_bills(*rows,forecast['caps'][str(g)]['offsets']))
                s,p=[v['timing'] for v in rows]
                pairs.append((s['makespan_ns'],p['makespan_ns'],s['completion_ns'][0],p['completion_ns'][0]))
            caps[str(g)]=dict(traffic=traffic,clock=clock_gate(pairs))
        exact=passed and all(v['advance'] for c in caps.values() for v in c['traffic'])
        return dict(ledger=pin,qualification=gate,prior=history,pack=PACK,fused=FUSED,horizon=4,
                    **(dict(mixed_screen=MIXED_SCREEN) if mixed else {}),
                    release_after=2,clock=True,physical_exact=exact,periods=periods,caps=caps,
                    advance=exact and all(c['clock']['passes'] for c in caps.values()))
    if mc1_down:
        reuse={}
        for g in ('2','4'):
            arms=[next(v for k,v in periods.items() if k.startswith(f'g{g}-') and k.endswith('-'+p))
                  for p in ('serial','paired')]
            reuse[g]=compare_bills(*arms,forecast['caps'][g]['offsets']) if delayed else reuse_result(*arms)
        return dict(ledger=pin,prior=history,pack=PACK,fused=FUSED,horizon=4,clock=False,periods=periods,
                    **(dict(delay_screen=SCREEN,release_after=2) if delayed else {}),
                    physical_exact=passed,reuse=reuse,advance=passed and all(r['advance'] for r in reuse.values()))
    from harpq.two_ready_stats import compare_clock
    return dict(ledger=pin,prior=history,gate=gate,clock=clock,periods=periods,passed=passed,
                comparison=compare_clock(periods) if clock and passed else None)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pin');p.add_argument('--gate');p.add_argument('--systems-history')
    p.add_argument('--mc1-down',type=Path);p.add_argument('--delayed',action='store_true')
    p.add_argument('--mixed',action='store_true');a=p.parse_args()
    print(json.dumps(report(**vars(a)),allow_nan=False,sort_keys=True))
