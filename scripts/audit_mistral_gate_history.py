"""Independently reconcile four real KV histories, file/H2D bills, expanded and external controls."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_mc1_physical_selector import phase
from audit_micro_wire import check_policy
from audit_qcompact import GPU,MANIFEST,MAP,LIB,PKG,FIT as PROBE,archive,require,verify_admission
from audit_qscan import LIB as QUEUE
from harpq.down_generation import PACK,FUSED
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_decode_history import verify_history_calls,price_decode
from harpq.micro_prefill import position_queue
from harpq.mistral_gate_history import FIT,check_calls,fidelity,jobs,summary
from harpq.mistral_quality import token_losses
from harpq.physical_cohort import PROMPT_DEV
from harpq.qconfirm import check_placement
from harpq.qresident import INDEX
from harpq.qscan import check_queue
from harpq.qsmall import verify_scope
from score_llama_control import GGUF
from score_mc1_history_q4 import payload
from audit_mc1_decode_history import EXE


def audit(root,panel,pin):
    raw=bound_bytes(root/'receipts.sha256',pin,16384).decode().splitlines()
    hashes={p:h for h,p in (line.split() for line in raw)}
    expected={f'r{i:02}-{arm}/{name}.json' for i,arm in jobs() for name in ('scope-start','scope-end','result')}
    require(len(hashes)==len(raw) and set(hashes)==expected|{f'ref-{a}/result.json' for a in ('control','fit','q4')})
    def doc(p):return json.loads(bound_bytes(root/p,hashes[p],2<<20))
    ids=np.load(BytesIO(bound_bytes(panel,PROMPT_DEV,65536)),allow_pickle=False)
    require(ids.shape==(64,65) and ids.dtype==np.int64)
    losses={str(i):{} for i in (0,63)}
    ref={a:doc(f'ref-{a}/result.json') for a in ('control','fit')}
    for a,v in ref.items():
        verify_admission(GPU,v['idle']);require((v['gpu'],v['arm'],v['mc1'],v['panel'],v['map'],v['pack'])==
            (GPU,a,PACK,PROMPT_DEV,MAP,FIT if a=='fit' else MANIFEST) and
            v['kv']==[[l,j,64] for l in range(32) for j in (0,63)] and 0<v['host_peak']<=4<<30)
    q=doc('ref-q4/result.json');require((q['gpu'],q['exe'],q['gguf'],q['panel'])==(GPU,EXE,GGUF,PROMPT_DEV))
    for j,(i,v) in enumerate(zip((0,63,63,0),q['periods'],strict=True)):
        d=root/'ref-q4';verify_admission(GPU,v['idle'])
        require(v['row']==i and v['input']==sha256(payload(ids[i])).hexdigest())
        check_placement({},33,bound_bytes(d/f'p{j}.stderr',v['stderr'],1<<20).decode())
        x=np.frombuffer(bound_bytes(d/f'p{j}.f32',v['raw'],64*32000*4),'<f4').reshape(1,64,32000)
        loss=token_losses(x,ids[i:i+1,1:])[0].tolist()
        require(losses[str(i)].setdefault('q4',loss)==loss and (j<2 or q['periods'][3-j]['raw']==v['raw']))
    def reference(arm,i):return archive(root/f'ref-{arm}'/f'r{i:02}.npz',ref[arm]['archives'][str(i)],64)
    periods=physical_periods(root,doc,ids,reference,losses)
    return dict(ledger=pin,panel=PROMPT_DEV,periods=periods,target_nll=losses,quality=summary(losses),
                qualified=all(p['fidelity']['pass'] for p in periods.values()),timing=False)


def physical_periods(root,doc,ids,reference,losses):
    periods={};seen=set();last=0;common=None
    for i,arm in jobs():
        tag=f'r{i:02}-{arm}';a,b,r=(doc(f'{tag}/{k}.json') for k in ('scope-start','scope-end','result'))
        require(verify_scope(a,b,2,last,seen)=='finished');last=b['end'];seen.add(b['scope'])
        check_policy(r);verify_admission(GPU,r['idle'])
        require((r['gpu'],r['manifest'],r['package'],r['map'],r['probe'],r['kernel'],r['index'],r['leaf_queue_kernel'])==
                (GPU,MANIFEST,PKG,MAP,PROBE,LIB,INDEX,QUEUE) and r['mc1']['pack']==PACK and r['mc1']['kernel']==FUSED
                and r['host_admission']==dict(gib=2,scope=b['scope'],total_gpu_cap_verified=False)
                and 0<r['host_peak']<=b['peak']<=2<<30 and r['host_cap']==2<<30 and r['swap_cap']==0
                and 0<r['gpu_allocated_peak']<=r['peak_reserved']<=r['gpu_allocator_cap']==1728<<20
                and r['pool']==dict(gpu=1056440320,ram=397541376) and r['static_gpu']==0
                and r['selector']==dict(policy='dynamic-retain',slot_bytes=472*4096))
        verify_history_calls(r['mc1']['calls'])
        g=r['development_gates'];require((g['arm'],g['pack'])==(arm,FIT if arm=='fit' else MANIFEST))
        check_calls(g['calls'])
        traj=r['panels']['teacher'];f=traj['prefill'];x,c=archive(root/tag/'teacher.npz',traj['archive'],64)
        xr,cr=reference(arm,i)
        require(f['inputs']==ids[i,:16].tolist() and f['predictions']==x[:16].argmax(1).tolist() and len(traj['steps'])==48
                and f['sources']==['disk']*224 and len(f['base_history'])==224 and f['embedding']==[16*8192]*2)
        for t in range(16):
            qq=position_queue(f['leaf_queue'],32,16,t)
            require(f['pages'][t]==check_queue(c[t],qq,resident_previous=c[t-1] if t else None))
        base=[sum(v[k] for v in f['base_history']) for k in (2,3)]
        pre=phase(base,f['embedding'],f['leaf_queue'],f['guest_read_bytes'])
        reads=0
        for t,s in enumerate(traj['steps'],16):
            require((s['input'],s['next'],s['cuda_kv_length'])==(ids[i,t],int(x[t].argmax()),t+1)
                    and s['embedding']==[8192]*2 and s['pages']==check_queue(c[t],s['leaf_queue']))
            actual=phase(s['base'],s['embedding'],s['leaf_queue'],s['guest_read_bytes'])
            bill=[3475251200,3803717632]
            require(all(actual[k]==v for k,v in price_decode(c[t],bill).items()))
            reads+=actual['read_requests']
        scheme=(g['calls'],f['base_history'],[s['sources'] for s in traj['steps']])
        if common is None:common=scheme
        else:require(scheme==common)
        for _,_,tier,n,h in g['calls']:require((n,h)==({'disk':(31195136,30277632),'ram':(0,30277632),'gpu':(0,0)}[tier]))
        losses[str(i)][arm]=token_losses(x[None],ids[i:i+1,1:])[0].tolist()
        sets=np.any(np.sort(c,axis=-1)!=np.sort(cr,axis=-1),axis=-1)
        periods[tag]=dict(fidelity=fidelity(x,xr,ids[i]),set_differences=int(sets.sum()),rank_differences=int(np.any(c!=cr,axis=-1).sum()),
                top1_agree=int((x.argmax(1)==xr.argmax(1)).sum()),read_extents=reads,decode_file_h2d=bill,
                prefill_file_h2d=pre['file_h2d'],scope=b['scope'],host_peak=b['peak'],reserved=r['peak_reserved'])
    for i in (0,63):require(periods[f'r{i:02}-fit']['prefill_file_h2d']==periods[f'r{i:02}-control']['prefill_file_h2d'])
    return periods


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('panel',type=Path);p.add_argument('pin')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
