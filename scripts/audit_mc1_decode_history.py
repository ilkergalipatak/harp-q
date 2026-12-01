"""Replay every native decode, selected read, target loss and matched-history Q4 score."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import numpy as np
from audit_mc1_deployment32 import index,panel_inputs,parent
from audit_mc1_long_positions import job,PRIOR_SCORES
from audit_mc1_physical_selector import phase
from audit_mc1_quarter import archive,bit_ids,ledger,read,require,verify_admission,verify_scope,GPU
from audit_micro_wire import check_policy
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_decode_history import CASES,LONG,PHYSICAL,decide,price_decode,remaining,replay_equal,verify_history_calls
from harpq.mc1_deployment32 import groups
from harpq.mistral_quality import token_losses
from harpq.qconfirm import check_placement
from harpq.qlayer import micro_pages
from harpq.qscan import check_queue
from score_mc1_history_q4 import GGUF,payload

WORKER='4341af89bb0bf47ef34875be45ed2f8a5616ef95bf5b8f01847c3a19cf397ff5'
EXE='86280600a646200f4f68b877558565d8b8a99cc0a719ad7d58d3abbd7c232e97'


def controls(d,inputs,pins,dep,p,roster):
    require(sha256_file(d/'score')==pins['q4/score']==EXE)
    doc=read(d/'source.json',pins['q4/source.json'])
    require((doc['exe'],doc['gguf'],doc['gpu'])==(EXE,GGUF,GPU))
    prior=read(dep/'q4/source.json',p['q4_source']);short={};ctrl={}
    required={(k,i) for _,k,i in roster}
    for (_,j,items),record in zip(groups()[:8],prior['runs'][:8],strict=True):
        tag=f'b{j}-r0';require(record['tag']==tag)
        if not required.intersection(items):continue
        buf=bound_bytes(dep/'q4'/(tag+'.f32'),record['raw'],8*16*32000*4)
        batch=np.frombuffer(buf,'<f4').reshape(8,16,32000)
        for n,item in enumerate(items):
            if item in required:short[item]=batch[n]
    order=[(*case,rev) for rev in (False,True) for case in (roster[::-1] if rev else roster)]
    for (name,k,i,rev),v in zip(order,doc['runs'],strict=True):
        tag=f'{k if roster==CASES else name}-r{int(rev)}';verify_admission(GPU,v['idle'])
        require(v['tag']==tag and v['input']==sha256(payload(inputs[k][i])).hexdigest())
        check_placement({},33,bound_bytes(d/(tag+'.stderr'),v['stderr'],1<<20).decode())
        x=np.frombuffer(bound_bytes(d/(tag+'.f32'),v['raw'],64*32000*4),'<f4').reshape(64,32000)
        require(np.isfinite(x).all() and np.array_equal(short[k,i].view('u4'),x[:16].view('u4')))
        if rev:require(np.array_equal(x.view('u4'),ctrl[k,i].view('u4')))
        else:ctrl[k,i]=x
    return ctrl


def audit(work,dep,long,previous,confirm,qual,mid,pin,panel=None):
    p=read(dep/'verified.json',PHYSICAL);lg=read(long/'verified.json',LONG);require(lg['physical']==PHYSICAL)
    pins=index(work/'receipts.sha256',pin);roster=remaining() if panel else CASES
    require(set(pins)=={'history-worker-v2.tgz','q4/source.json','q4/score'}|(
        {'panel-overlay.tgz'} if panel else set())|{
        f'{tag}/{n}.json' for tag,_,_ in roster for n in ('scope-start','scope-end','result')})
    require(pins['history-worker-v2.tgz']==WORKER);bound_bytes(work/'history-worker-v2.tgz',WORKER,1<<20)
    dp=index(dep/'panel.sha256',p['physical_ledger']);lr=ledger(long/'workers.sha256',lg['workers'])
    previous_pins=ledger(previous/'scores.sha256',PRIOR_SCORES)
    longq=json.loads(bound_bytes(long/'q4-losses.json',lg['q4'],2<<20))
    inputs=panel_inputs(confirm);qs=controls(work/'q4',inputs,pins,dep,p,roster)
    _,warm,_,_=parent(qual,mid);old_step=warm['panels']['own']['steps'][1]
    warm_bill=phase(old_step['base'],old_step['embedding'],old_step['leaf_queue'],old_step['guest_read_bytes'])['file_h2d']
    seen={v['scope'] for v in p['periods'].values()};last=max(v['end'] for v in p['periods'].values());out={}
    if panel:
        seedpin,srcpin=panel;first=dep/'history64-v2'
        require(pins['panel-overlay.tgz']==srcpin);bound_bytes(work/'panel-overlay.tgz',srcpin,1<<20)
        seed=read(first/'verified.json',seedpin)
        rebuilt=audit(first,dep,long,previous,confirm,qual,mid,seed['receipts'])
        require(replay_equal(seed,rebuilt))
        oldpins=ledger(first/'receipts.sha256',seed['receipts'])
        for t,k,_ in CASES:
            out[t]=rebuilt['rows'][k];seen.add(out[t]['scope'])
            s=t+'/scope-end.json';last=max(last,read(first/s,oldpins[s])['end'])
    for tag,k,i in roster:
        def get(n):return read(work/tag/(n+'.json'),pins[tag+'/'+n+'.json'])
        a,b,r=(get(n) for n in ('scope-start','scope-end','result'))
        require(verify_scope(a,b,2,last,seen)=='finished' and 0<b['peak']<=2<<30);last=b['end'];seen.add(b['scope'])
        verify_admission(GPU,r['idle']);check_policy(r)
        oldtag=f'g2-d{i:03}-{k}';name=oldtag+'/result.json';old=read(dep/name,dp[name])
        require(all(r[key]==old[key] for key in ('gpu','manifest','map','package','probe','kernel','index','pool',
                'shared_gpu','static_gpu','leaf_queue_kernel','selector','host_kernel','host_cap','swap_cap','gpu_allocator_cap')))
        require(r['mc1']['kernel']==old['mc1']['kernel'] and r['mc1']['pack']==old['mc1']['pack']
                and r['host_admission']==dict(gib=2,scope=b['scope'],total_gpu_cap_verified=False)
                and 0<r['host_peak']<=b['peak'] and r['memory_events']['oom']==r['memory_events']['oom_kill']==0
                and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap'] and set(r['panels'])=={'teacher'}
                and not any(t in r for t in ('fixed_bands','causal_block','layer_replay','boundary','quarter_capture')))
        calls=verify_history_calls(r['mc1']['calls']);trajectory=r['panels']['teacher'];f=trajectory['prefill'];of=old['panels']['own']['prefill']
        require(f.keys()==of.keys() and all(f[j]==of[j] for j in f if j not in ('ns','guest_read_bytes')))
        ids=inputs[k][i];x,c=archive(work/tag/'teacher.npz',trajectory['archive'],64)
        require(np.array_equal(c,micro_pages(c[...,::8]//8)) and bit_ids(x[:16],c[:16])==p['periods'][oldtag]['bits']
                and f['inputs']==ids[:16].tolist() and len(trajectory['steps'])==48)
        steps=[]
        for pos,s in enumerate(trajectory['steps'],16):
            require((s['input'],s['next'],s['cuda_kv_length'])==(ids[pos],int(x[pos].argmax()),pos+1)
                    and all(s[j]==old_step[j] for j in ('base','embedding','sources'))
                    and s['pages']==check_queue(c[pos],s['leaf_queue']))
            bill=phase(s['base'],s['embedding'],s['leaf_queue'],s['guest_read_bytes'])
            require(all(bill[j]==v for j,v in price_decode(c[pos],warm_bill).items()))
            steps.append(dict(kv=pos+1,**bill))
        h,q=[token_losses(y[None],ids[None,1:])[0] for y in (x,qs[k,i])]
        dh=job(long,previous,k,i//64,previous_pins,lr[f'{k}-{i//64}-targets/result.json'])[0][i%64]
        dq=np.array(longq[k][i]);d=h-q
        require(np.max(np.abs(d[:16]-p['periods'][oldtag]['position_deltas']))<1e-12)
        spans={}
        for key,slice_ in [('prefill',slice(0,16)),('decode',slice(16,64))]:
            sl=slice_;v=float(d[sl].mean())
            spans[key]=dict(targets=len(d[sl]),nll_h=float(h[sl].mean()),nll_q=float(q[sl].mean()),delta=v,ppl_pct=100*math.expm1(v),
                harp_vs_dense_mean=float((h-dh)[sl].mean()),harp_vs_dense_max_abs=float(np.abs(h-dh)[sl].max()),
                q4_vs_dense_mean=float((q-dq)[sl].mean()),q4_vs_dense_max_abs=float(np.abs(q-dq)[sl].max()))
        out[tag if panel else k]=dict(row=i,scope=b['scope'],peak=b['peak'],reserved=r['peak_reserved'],calls=calls,
                    prefill_bits=bit_ids(x[:16],c[:16]),prefill_file_h2d=p['periods'][oldtag]['phase']['file_h2d'],
                    spans=spans,decode=steps,position_deltas=d.tolist())
    result=dict(physical=PHYSICAL,long=LONG,worker=WORKER,receipts=pin,qualification=True,
                quality_gate=decide(out) if panel else None,timing=False,rows=out)
    if panel:result.update(sentinel=seedpin,overlay=srcpin)
    return result


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('work','dep','long','previous','confirm','qual','mid','pin'):
        ap.add_argument(k,type=str if k=='pin' else Path)
    ap.add_argument('--panel',nargs=2,metavar=('SENTINEL_SHA','OVERLAY_SHA'))
    print(json.dumps(audit(**vars(ap.parse_args())),sort_keys=True,allow_nan=False))
