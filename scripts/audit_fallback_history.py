"""Portable full-history replay: score sealed logits and price every actual selected request."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_qcompact import MANIFEST
from harpq import qlang
from harpq.anchor_residency import choose_slots,sizes
from harpq.down_fallback import geometry,wire
from harpq.down_generation import FUSED
from harpq.fallback_history import depth,extents,fidelity
from harpq.lazy_experts import bound_bytes
from harpq.micro_prefill import position_queue
from harpq.mistral_quality import token_losses
from harpq.mistral_spec import PROJECTIONS
from harpq.mixtral_wsl import verify_admission
from harpq.qscan import check_queue
from harpq.qsmall import admission_limits
from qualify_down_fallback import TABLE,GPU
from run_fallback_history_wsl import CAT

KERNEL='132bca150bd6b01eb4b2dac862a9963d73d970a9212ccb8e6ba694cb9c19a7f7'
DENSE={'ordinary':'19032437bfd5f2c66d27964791b30e04e914a76c48ef46b52fe45ef2058c8d3c',
       'learned':'be5fd5d06b2e2c5b6c76d86f61fc1b4d0010863015b38a21fe9b0ebc7a8cba20'}


def read(path,pin,limit=1<<20):return json.loads(bound_bytes(path,pin,limit))


def one(arm,r,root,ids,idx,slots,ref):
    verify_admission(GPU,r['idle']);g,h,cap=admission_limits(2)
    full=arm=='full'
    if (ref is None)!=full or (r['gpu'],r['arm'],r['catalog'],r['kernel'],r['table_h2d'])!=(
        GPU,arm,None if full else CAT,FUSED if full else KERNEL,0 if full else 4096):
        raise ValueError('wrong worker')
    table=None if full else TABLE if arm=='learned' else sha256(wire({d:geometry(d)[0] for d in (2,3)})).hexdigest()
    pools={tier:sum(s for t,_,s in slots.values() if t==tier) for tier in ('gpu','ram')}
    if (r['table']!=table or r['slots']!={k:list(v) for k,v in slots.items()} or r['pool']!=pools or
        not 0<pools['gpu']<=g-(8<<20) or not 0<pools['ram']<=h-(8<<20) or
        not 0<r['peak']<=cap or not 0<r['host_peak']<=2<<30 or any(r['events'][k]!='0' for k in ('oom','oom_kill'))):
        raise ValueError('placement or memory')
    with np.load(BytesIO(bound_bytes(root/'outputs.npz',r['out'],32<<20)),allow_pickle=False) as z:
        logits,up,down=[z[k] for k in ('logits','up','down')]
    if (logits.shape!=(68,32000) or logits.dtype!=np.float32 or not np.isfinite(logits).all() or
        up.shape!=(68,32,472) or down.shape!=(68,32,0 if full else 112) or up.dtype!=np.uint16 or down.dtype!=np.uint16 or
        not np.array_equal(up.reshape(68,32,59,8)%8,np.broadcast_to(np.arange(8),(68,32,59,8))) or
        np.any(np.diff(up.reshape(68,32,59,8).astype('i4'),axis=3)!=1)):
        raise ValueError('incomplete trajectory or groups')
    predictions=logits.argmax(1).tolist()
    if r['predictions']!=predictions or r['inputs']!=ids[:64].tolist()+predictions[63:67]:
        raise ValueError('not the original supplied history and four self-fed forwards')
    order=[f'model.layers.{i}.{name}' for i in range(32) for name in PROJECTIONS]
    wall=[];by_step=[];selected_down=0
    for t,st in zip([0,*range(16,68)],r['steps'],strict=True):
        c=1 if t else 16
        if ((st['count'],st['start'],st['kv'],st['row'])!=(c,t,t+c,c*8192) or st['ns']<=0 or
            st['guest']<0 or [x[0] for x in st['base']]!=order):raise ValueError('forward mismatch')
        file=h2d=st['row']
        for row,tier in zip(st['base'],st['sources'],strict=True):
            n,d,rf,rh=row;level=depth(n,full=full);f,b=sizes(idx[n],level);want=slots.get(n,('disk',))[0] if t else 'disk'
            if (tier,d,rf,rh)!=(want,level,f*(want=='disk'),b*(want!='gpu')):raise ValueError('base bill')
            file+=rf;h2d+=rh
        if len(st['down'])!=(0 if full else 32*c):raise ValueError('missing or extra down requests')
        for j in range(c):
            f,h,_=check_queue(up[t+j],position_queue(st['up'],32,c,j));file+=f;h2d+=h
            if full:continue
            for i in range(32):
                reads=extents(down[t+j,i].tolist());nr,rf,rh=st['down'][i*c+j]
                if (nr,rf,rh)!=(len(reads),sum(z for _,z in reads),4096+112*65536):
                    raise ValueError('down I/O mismatch')
                file+=rf;h2d+=rh;selected_down+=112
        by_step.append([file,h2d]);wall.append(st['ns']/1e6)
    losses=token_losses(logits[None,:64],ids[None,1:])[0]
    err=None if full else fidelity(losses,ref);decode=by_step[1:49]
    if len(set(map(tuple,decode)))!=1:raise ValueError('expected warm fixed-quota bytes')
    return dict(fidelity=err,suffix_nll=float(losses[16:].mean()),prefill_nll=float(losses[:16].mean()),
        prefill_file_h2d=by_step[0],warm_file_h2d=decode[0],history_file_h2d=np.sum(by_step,axis=0).tolist(),
        shared_startup_file_device=[r['shared_file'],r['shared_device']],table_startup_h2d=r['table_h2d'],
        warm_mean_p95_ms=[float(np.mean(wall[1:49])),float(np.percentile(wall[1:49],95))],
        free_predictions=predictions[64:],first_free_input=predictions[63],down_packets=selected_down,
        host_peak=r['host_peak'],reserved_peak=r['peak'],output_sha=r['out']),losses


def audit(a):
    ids=np.load(BytesIO(bound_bytes(a.panel,qlang.PINS['fit'],65536)),allow_pickle=False)
    if ids.shape!=(32,65) or ids.dtype!=np.int64:raise ValueError('panel')
    idx=read(a.manifest,MANIFEST)['matrices'];g,h,_=admission_limits(2)
    slots=choose_slots(idx,{n:depth(n) for n in idx},g-(8<<20),h-(8<<20))
    reports={};loss={};scopes=set();boots=set()
    for arm,pin in zip(DENSE,a.pins,strict=True):
        r=read(a.root/arm/'result.json',pin,8<<20);scopes.add(r['scope']);boots.add(r['boot'])
        ref=read(a.dense/arm/'result.json',DENSE[arm])['target_losses'][0]
        reports[arm],loss[arm]=one(arm,r,a.root/arm,ids[0],idx,slots,ref)
    if len(boots)!=1 or len(scopes)!=2 or any(reports['ordinary'][k]!=reports['learned'][k] for k in
        ('history_file_h2d','warm_file_h2d','prefill_file_h2d','shared_startup_file_device','table_startup_h2d')):
        raise ValueError('unmatched arms')
    return dict(qualified=all(r['fidelity']['passed'] for r in reports.values()),arms=reports,
        single_history_suffix_ppl_pct=float(100*np.expm1((loss['learned']-loss['ordinary'])[16:].mean())),
        raw=dict(zip(DENSE,a.pins,strict=True)),catalog=CAT)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','dense','manifest','panel'):p.add_argument(k,type=Path)
    p.add_argument('pins',nargs=2);print(json.dumps(audit(p.parse_args()),sort_keys=True,allow_nan=False))
