"""Replay sealed prompt-only rolling-dense and streamed Mistral receipts, including failures."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np

from audit_micro_teacher import (archive,check_policy,check_queue,compare_outputs,ledger,position_queue,
                                read,require,verified_base,verify_scope,warm_traffic)
from audit_micro_wire import FIT,GPU,MANIFEST,MAP,PERIODS,verify_admission
from audit_page_clamp import PRIOR
from harpq.anchor_wire import encode_request,score_events
from harpq.micro_generation import aligned,registered_prompt,trajectory_pass,verify_rolling
from harpq.mistral_spec import names
from harpq.qlang import depth
from harpq.qlayer import micro_pages


def dense_bytes(manifest):
    matrices=read(manifest,MANIFEST)['matrices']
    require(set(matrices)==names(True)[0])
    def stages(name):
        if name.endswith('.up_proj'):return 3
        if name.endswith('.down_proj') and int(name.split('.')[2]) in (1,24,29,30):return 4
        return depth(name,'full')
    return sum(sum(v['size'][:stages(n)]) for n,v in matrices.items())


def physical(r,prior,end,g,ids,x,c):
    check_policy(r)
    require(all(r[k]==prior[k] for k in ('kernel','index','package','pool','static_gpu','shared_gpu',
        'host_cap','swap_cap','host_study','host_kernel','leaf_queue_kernel','gpu_allocator_cap'))
        and r['host_admission']==dict(gib=g,scope=end['scope'],total_gpu_cap_verified=False)
        and r['host_cap']==g<<30 and r['swap_cap']==r['memory_events']['oom']==r['memory_events']['oom_kill']==0
        and 0<r['host_peak']<=end['peak'] and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']
        and set(r['panels'])=={'own'})
    p=r['panels']['own'];f=p['prefill'];ref=prior['panels']['teacher'];pred=x.argmax(1).tolist()
    require(f['inputs']==ids[:16] and f['predictions']==pred[:16] and f['embedding']==[16*8192]*2
            and len(f['pages'])==16 and len(p['steps'])==len(ids)-16)
    base=verified_base(f['base_history'],f['sources'],ref['prefill']['base_history'])
    for j,v in enumerate(f['pages']):
        require(check_queue(c[j],position_queue(f['leaf_queue'],32,16,j))==v)
    pre=[base[i]+f['embedding'][i]+sum(v[i] for v in f['pages']) for i in (0,1)]
    require(pre==[5902041088,5788270592])
    post=[0,0]
    for j,step in enumerate(p['steps'],16):
        require(step['input']==ids[j] and step['next']==pred[j] and
                all(step[k]==ref['steps'][0][k] for k in ('base','embedding','sources'))
                and check_queue(c[j],step['leaf_queue'])==step['pages'])
        bill=warm_traffic(step)
        require(bill==({2:3475251200,4:1697128448}[g],3803717632))
        for i in (0,1):post[i]+=bill[i]
    return dict(prefill_file_h2d=pre,decode_file_h2d=post,torch_reserved=r['peak_reserved'])


def audit(root,pin,parent,manifest,*,replicate=False,down=False,midpoint=False):
    require(not midpoint or (down and not replicate))
    pins=ledger(root/'receipts.sha256',pin);old=parent/'teacher64-v1'
    prior=ledger(old/'receipts.sha256',PRIOR);bill=dense_bytes(manifest)
    keys=('scope-start','scope-end','result','stream')
    require(set(pins)=={f'{tag}/{k}.json' for tag in PERIODS for k in keys})
    new_pair=None
    horizon=4 if down else 16
    if down:
        from audit_down_cell_fused import QUALITY
        from harpq.down_generation import PACK,FUSED,verify_calls
        from harpq.micro_teacher import first_row
        q=read(root.parent/'external-v1/verified.json',QUALITY)
        op=read(root.parent/'fused-v1/verified.json','211aba92d9d74ca18d00804e0b8245893d74fc4c810f425c92e23f43998cd8f4')
        require(not replicate and q['advance'] and q['pack']==op['pack']==PACK)
        if midpoint:
            from audit_down_issued import compare
            from harpq.down_generation import midpoint_files,transfer_floor
            from harpq.qsmall import admission_limits
            previous_issued=read(root.parent/'full-free4-v1/issued-v1/verified.json',
                                 'e92552eeab91f4884001164c542178ddf74c1a9bf97e780a1eddbb2c589850ca')
            require(previous_issued['primary_passed'] is False)
            new_pair=midpoint_files(parent/'panels/ids.npy',parent/'second-source-score-v1/panels/ids.npy')
            issued={}
    if replicate:
        from harpq.micro_generation import load_systems_pair
        new_pair=load_systems_pair(parent/'panels/ids.npy',parent/'second-source-score-v1/panels/ids.npy')
    dense={};seen=set();previous=0;periods={};first={};cross={}
    for tag in PERIODS:
        h,role,key=tag.split('-');g=int(h[1:]);path=root/tag
        a,b,r,wire=[read(path/(k+'.json'),pins[f'{tag}/{k}.json']) for k in keys]
        require(verify_scope(a,b,g,previous,seen)=='finished' and b['peak']<=g<<30)
        previous=b['end'];seen.add(b['scope']);verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['map'],r['probe'])==(GPU,MANIFEST,MAP,FIT))
        panel=parent if key=='wiki' else parent/'second-source-score-v1'
        prompt=registered_prompt(panel/'panels/ids.npy',key) if new_pair is None else new_pair[key]
        if down and not midpoint:prompt=first_row(panel/'panels/ids.npy',key)[:16]
        req=encode_request(prompt,horizon,'own')
        require(wire['rc']==0 and wire['request']==req and
                a['begin']<=wire['launch']<wire['events'][-1][1]<=b['end'])
        ev=score_events(wire['launch'],wire['events'],req,'own');require(ev==wire['scores'])
        tokens=ev['tokens'];ids=prompt+tokens[:-1];n=len(ids)
        arc=r['archive'] if role=='oracle' else r['panels']['own']['archive']
        x,c=archive(path/'own.npz',arc,n)
        require(x[15:].argmax(1).tolist()==tokens and np.array_equal(c,micro_pages(c[...,::8]//8)))
        s=periods[tag]=dict(tokens=tokens,stop=ev['stop'],positions=n,peak_host=b['peak'])
        if down:
            meta=r['mc1'];require(meta['pack']==PACK)
            s['qualified_down_calls']=verify_calls(meta['calls'],len(tokens))
            if role=='physical':require(meta['kernel']==FUSED)
        if role=='oracle':
            require(r['inputs']==ids and r['emitted']==tokens)
            if down:
                require(meta['forwards']==[[16+j,bill] for j in range(len(tokens))])
                s['dense_weight_file_bytes']=bill*len(tokens)
            else:s['dense_weight_file_bytes']=verify_rolling(r['rolling_calls'],len(tokens),bill)
            dense[key]=(tokens,x,c)
            if midpoint:
                xi,ci=archive(path/'issued.npz',r['issued'],n)
                require(xi[15:].argmax(1).tolist()==tokens and np.array_equal(ci,micro_pages(ci[...,::8]//8))
                        and np.array_equal(xi[-1].view('u4'),x[-1].view('u4')) and np.array_equal(ci[-1],c[-1]))
                issued[key]=(xi,ci)
                s.update(issued_archive=r['issued'],issued_vs_final=compare(xi,ci,x,c))
            continue
        ref=read(old/tag/'result.json',prior[f'{tag}/result.json'])
        s.update(physical(r,ref,b,g,ids,x,c))
        ref_tokens,y,p=dense[key]
        match=aligned(ref_tokens,tokens,y,x,horizon=horizon);k=match['compared_positions']
        proof=compare_outputs(x[:k],c[:k],(y[:k],p[:k]))
        s.update(match=match,strict_common=proof,
                 full_pass=trajectory_pass(match,proof,ordered=replicate or down))
        if down:
            steps=r['panels']['own']['steps'];pf=r['panels']['own']['prefill']
            guest=[v['guest_read_bytes'] for v in [pf,*steps]]
            require(all(type(v) is int and v>=0 for v in guest))
            s.update(guest_proc_read_bytes=guest,decode_steps=len(steps),
                     warm_file_h2d=[list(warm_traffic(v)) for v in steps],
                     ordered_differences=[[t,i] for t in range(k) for i in range(32)
                                          if not np.array_equal(c[t,i],p[t,i])])
            if midpoint:
                yi,pi=issued[key]
                mi=aligned(ref_tokens,tokens,yi,x,horizon=horizon);ki=mi['compared_positions']
                proof_i=compare(x[:ki],c[:ki],yi[:ki],pi[:ki])
                s.update(issued_common=proof_i,issued_match=mi,issued_pass=trajectory_pass(mi,proof_i,ordered=True))
                s['h2d_bounds']=[transfer_floor(pf['base_history'],v['pages'][1],v['embedding'][1],
                    admission_limits(g)[0],warm_traffic(v)[1]) for v in steps]
                require(all(h['unique_demand']-h['actual']==r['pool']['gpu'] for h in s['h2d_bounds']))
        if key not in first:first[key]=(tokens,x,c)
        else:
            before,z,choices=first[key]
            cross[key]=bool(tokens==before and np.array_equal(x.view('u4'),z.view('u4')) and np.array_equal(c,choices))
    result=dict(ledger=pin,periods=periods,physical_exact=cross,dense_bytes_per_forward=bill,
                passed=set(cross)=={'wiki','play'} and all(cross.values())
                and all(s['full_pass'] for tag,s in periods.items() if '-physical-' in tag))
    if replicate:result["systems_replication"]={"wiki":1,"play":2}
    if down:result.update(pack=PACK,fused=FUSED,horizon=4,prompt_row=0)
    if midpoint:
        phys=[s for tag,s in periods.items() if '-physical-' in tag]
        final_ok=all(s['full_pass'] for s in phys);issued_ok=all(s['issued_pass'] for s in phys)
        result.update(prompt_row=256,vs_final_passed=final_ok,vs_issued_passed=issued_ok,
                      passed=result['passed'] and issued_ok)
    return result


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('pin')
    p.add_argument('confirmation',type=Path);p.add_argument('manifest',type=Path)
    p.add_argument('--systems-replication',action='store_true')
    p.add_argument('--mc1-down',action='store_true')
    p.add_argument('--mc1-midpoint',action='store_true')
    a=p.parse_args()
    print(json.dumps(audit(a.study,a.pin,a.confirmation,a.manifest,replicate=a.systems_replication,
                           down=a.mc1_down,midpoint=a.mc1_midpoint),sort_keys=True,allow_nan=False))
