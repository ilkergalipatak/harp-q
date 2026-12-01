"""Reconcile prompt-only MC1 selectors with their own issued oracles, queues and one scratch."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_free_generation import archive,check_policy,check_queue,compare_outputs,ledger,position_queue
from audit_micro_teacher import read,require,verified_base,verify_scope
from audit_micro_wire import FIT,GPU,MANIFEST,MAP,PERIODS,verify_admission
from harpq.anchor_wire import encode_request,score_events
from harpq.down_generation import FUSED,PACK,midpoint_files,verify_calls
from harpq.fixed_band_evidence import ranks_from_votes
from harpq.lazy_experts import bound_bytes
from harpq.mc1_physical_selector import QUALITY,SCREEN,policy
from harpq.micro_generation import aligned,trajectory_pass
from harpq.qlayer import micro_pages
from screen_mc1_selector_slot import BYTES,MID

WORKER='377ab14a52c54f6482a4b51c5dc9e3cdc7e10f955d8eea8c83a9d602a9b5d248'
ARMS=('fixed-reload','fixed-retain','dynamic-retain')


def phase(base,embedding,rows,guest):
    req,submit,n,cqe=[sum(row[i] for row in rows) for i in (1,2,4,5)]
    misses=sum(row[4]>0 for row in rows)
    require(all(row[1]==row[5] for row in rows) and type(guest) is int and guest>=0)
    return dict(file_h2d=[base[i]+embedding[i]+n for i in (0,1)],read_requests=req,completions=cqe,
                submissions=submit,hits=len(rows)-misses,misses=misses,guest_read_bytes=guest)


def physical(r,old,end,g,arm,ids,tokens,x,c,prediction):
    check_policy(r)
    require(all(r[k]==old[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
        'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap')))
    require(r['selector']==dict(policy=arm,slot_bytes=BYTES) and r['mc1']['kernel']==FUSED and
            r['host_admission']==dict(gib=g,scope=end['scope'],total_gpu_cap_verified=False)
            and 0<r['host_peak']<=end['peak']<=g<<30 and r['host_cap']==g<<30
            and r['memory_events']['oom']==r['memory_events']['oom_kill']==r['swap_cap']==0
            and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']==1728<<20)
    p=r['panels']['own'];f=p['prefill'];baseline=old['panels']['own']
    require(set(r['panels'])=={'own'} and len(p['steps'])==len(tokens)-1 and len(f['pages'])==16 and
            f['inputs']==ids[:16] and f['predictions']==x[:16].argmax(1).tolist() and f['embedding']==[16*8192]*2)
    base=verified_base(f['base_history'],f['sources'],baseline['prefill']['base_history'])
    for j in range(16):
        require(check_queue(c[j],position_queue(f['leaf_queue'],32,16,j),
                            resident_previous=c[j-1] if j and policy(arm)[1] else None)==f['pages'][j])
    out=[phase(base,f['embedding'],f['leaf_queue'],f['guest_read_bytes'])]
    for t,s in enumerate(p['steps'],16):
        require(s['input']==ids[t] and s['next']==tokens[t-15] and
                all(s[k]==baseline['steps'][t-16][k] for k in ('base','sources','embedding'))
                and s['pages']==check_queue(c[t],s['leaf_queue']))
        out.append(phase(s['base'],s['embedding'],s['leaf_queue'],s['guest_read_bytes']))
    for j,o in enumerate(out):
        if arm=='fixed-reload':
            ref=prediction['one_slot']['fixed'][j]
            ok=o['hits']==0 and o['file_h2d']==prediction['measured_dynamic_file_h2d'][j] and o['read_requests']==ref['read_requests']*(16 if j==0 else 1)
        else:
            ref=prediction['one_slot']['fixed' if arm=='fixed-retain' else 'dynamic'][j]
            ok=all(o[k]==v for k,v in ref.items())
        o['forecast_match']=ok
    return out


def bit_ids(x,c):return [sha256(v.tobytes()).hexdigest() for v in (x.view('u4'),c)]


def report(study,pin,d,ext,confirm,lang):
    quality=read(ext/'verified.json',QUALITY);screen=read(ext/'slot-extents.json',SCREEN)
    parent=d/'replicate-midpoint-v1';mid=read(parent/'verified.json',MID)
    require(quality['quality_gate'] and quality['pack']==mid['pack']==PACK and
            screen['parent']==MID and mid['vs_issued_passed'] and mid['prompt_row']==256)
    oldpins=ledger(parent/'receipts.sha256',mid['ledger'])
    files=ledger(study/'receipts.sha256',pin)
    roster=[(arm,tag) for arm in ARMS for tag in PERIODS if arm=='fixed-reload' or '-physical-' in tag]
    require(set(files)=={'worker.tgz'}|{f'{arm}/{tag}/{name}.json' for arm,tag in roster
            for name in ('result','scope-end','scope-start','stream')} and files['worker.tgz']==WORKER)
    bound_bytes(study/'worker.tgz',WORKER,1<<20)
    prompts=midpoint_files(confirm/'panels/ids.npy',confirm/'second-source-score-v1/panels/ids.npy')
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz',MAP,2<<20)),allow_pickle=False) as z:
        fixed=np.stack([ranks_from_votes(s) for s in z['s']])
    oracle={};controls={};periods={};seen=set();last=0
    for arm,tag in roster:
        prefix=f'{arm}/{tag}';folder=study/prefix
        g,role,key=tag.split('-');g=int(g[1])
        r,a,b,w=[read(folder/(n+'.json'),files[f'{prefix}/{n}.json']) for n in ('result','scope-start','scope-end','stream')]
        require(verify_scope(a,b,g,last,seen)=='finished' and b['peak']<=g<<30 and b['events']['oom']==b['events']['oom_kill']==0)
        last=b['end'];seen.add(b['scope']);verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'],r['mc1']['pack'])==(GPU,MANIFEST,MAP,FIT,PACK))
        req=encode_request(prompts[key],4,'own')
        require(w['request']==req and w['rc']==0 and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        ev=score_events(w['launch'],w['events'],req,'own');require(ev==w['scores'])
        tokens=ev['tokens'];n=15+len(tokens);ids=prompts[key]+tokens[:-1]
        rec=r if role=='oracle' else r['panels']['own']
        x,c=archive(folder/'own.npz',rec['archive'],n)
        require(x[15:].argmax(1).tolist()==tokens and np.array_equal(c,micro_pages(c[...,::8]//8)))
        if arm!='dynamic-retain':require(np.all(c==fixed[None,:,:]))
        result=periods[prefix]=dict(tokens=tokens,stop=ev['stop'],positions=n,host_peak=b['peak'],
            calls=verify_calls(r['mc1']['calls'],len(tokens)),bits=bit_ids(x,c))
        if role=='oracle':
            require(r['inputs']==ids and r['emitted']==tokens and r['mc1']['forwards']==[
                [16+j,mid['dense_bytes_per_forward']] for j in range(len(tokens))])
            y,p=archive(folder/'issued.npz',r['issued'],n)
            require(np.all(p==fixed[None,:,:]) and y[15:].argmax(1).tolist()==tokens)
            oracle[key]=tokens,y,p
            continue
        old=read(parent/tag/'result.json',oldpins[f'{tag}/result.json'])
        phases=physical(r,old,b,g,arm,ids,tokens,x,c,screen['periods'][tag])
        if arm=='dynamic-retain':
            hist='g4-oracle-'+key;previous=read(parent/hist/'result.json',oldpins[hist+'/result.json'])
            dense=previous['emitted'];y,p=archive(parent/hist/'issued.npz',previous['issued'],15+len(dense))
            rx,rc=archive(parent/tag/'own.npz',old['panels']['own']['archive'],mid['periods'][tag]['positions'])
            exact=bit_ids(rx,rc)==result['bits']
        else:
            dense,y,p=oracle[key]
            if arm=='fixed-reload':controls.setdefault(key,result['bits'])
            exact=controls[key]==result['bits']
        match=aligned(dense,tokens,y,x,horizon=4);k=match['compared_positions']
        proof=compare_outputs(x[:k],c[:k],(y[:k],p[:k]))
        result.update(exact=exact,trajectory=match,oracle=proof,phases=phases,torch_peak_reserved=r['peak_reserved'],
                      passed=exact and trajectory_pass(match,proof,ordered=True) and all(s['forecast_match'] for s in phases))
    return dict(ledger=pin,quality=QUALITY,screen=SCREEN,prior=MID,periods=periods,scope_count=len(seen),
                qualified=all(r['passed'] for k,r in periods.items() if '-physical-' in k),clock=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('pin')
    for k in ('down','external','confirm','lang'):p.add_argument(k,type=Path)
    a=p.parse_args();print(json.dumps(report(a.study,a.pin,a.down,a.external,a.confirm,a.lang),sort_keys=True,allow_nan=False))
