"""Replay the two incremental deployment spot checks from raw scores and actual I/O."""
import argparse,json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_fallback_history import (read,bound_bytes,verify_admission,GPU,TABLE,KERNEL,CAT,sizes,
    admission_limits,choose_slots,depth,wire,geometry,token_losses,check_queue,position_queue,PROJECTIONS,MANIFEST)
from audit_fallback_decode_queue import arrays,RING
from audit_gate_table_dev import Q4
from harpq.physical_cohort import PROMPT_DEV
from harpq.mc1_band_queue_receipts import ranges,check_bill
from harpq.stream_transfer import ROWS,inputs,contrast

TRANSFER='c8e0693e481919e266b388ee333b1ee670e1021df4e72429f604ff9a81dc123c'

def audit(root,transfer,manifest,panel,q4,pins):
    ids=np.load(BytesIO(bound_bytes(panel,PROMPT_DEV,65536)),allow_pickle=False)
    prior=read(transfer/'verified.json',TRANSFER);q=read(q4,Q4)
    if not prior['advance'] or q['panel']!=PROMPT_DEV:raise ValueError('admission')
    idx=read(manifest,MANIFEST)['matrices'];g,h,cap=admission_limits(2)
    slots=choose_slots(idx,{n:depth(n) for n in idx},g-(8<<20),h-(8<<20))
    pool={tier:sum(s for t,_,s in slots.values() if t==tier) for tier in ('gpu','ram')}
    order=[f'model.layers.{i}.{n}' for i in range(32) for n in PROJECTIONS]
    loss=np.zeros((2,2,64));ref=np.empty_like(loss);results={};boots=set();scopes=set();times=[]
    for j,(row,arm) in enumerate(( (r,a) for r in ROWS for a in ('ordinary','learned') )):
        k=j%2;i=j//2;key=f'row-{row}/dev-{arm}';p=root/key;r=read(p/'result.json',pins[j],16<<20)
        d=read(transfer/f'runs/{arm}-{i}/result.json',prior['pins'][2*k+i]);ref[i,k]=d['target_losses'][0]
        verify_admission(GPU,r['idle']);boots.add(r['boot']);scopes.add(r['scope']);times.append((r['begin'],r['end']))
        table=TABLE if k else sha256(wire({j:geometry(j)[0] for j in (2,3)})).hexdigest()
        if (r['inputs']!=inputs(ids,row).tolist() or (r['arm'],r['table'],r['ring'],r['kernel'],r['gpu'],r['catalog'])!=(
            'dev-'+arm,table,RING,KERNEL,GPU,CAT) or (r['table_h2d'],r['shared_file'],r['shared_device'])!=
            (4096,262676480,525352960) or r['slots']!={n:list(v) for n,v in slots.items()} or r['pool']!=pool or
            not 0<r['host_peak']<=2<<30 or not 0<r['peak']<=cap or any(r['events'][z]!='0' for z in ('oom','oom_kill'))):
            raise ValueError('wrong worker, history or placement')
        a=arrays(p,r);logits,up,down=[a[z] for z in ('logits','up','down')]
        if (logits.shape!=(64,32000) or logits.dtype!=np.float32 or not np.isfinite(logits).all() or
            r['predictions']!=logits.argmax(1).tolist() or up.shape!=(64,32,472) or down.shape!=(64,32,112) or
            up.dtype!=np.uint16 or down.dtype!=np.uint16 or np.any(up.reshape(64,32,59,8)%8!=np.arange(8)) or
            np.any(np.diff(up.astype('i4').reshape(64,32,59,8),axis=-1)!=1)):raise ValueError('invalid outputs')
        bills=[];submits=reads=0
        for t,st in zip([0,*range(16,64)],r['steps'],strict=True):
            c=1 if t else 16;f=b=st['row']
            if ((st['count'],st['start'],st['kv'],f)!=(c,t,t+c,8192*c) or st['ns']<=0 or
                [x[0] for x in st['base']]!=order):raise ValueError('execution order')
            for (n,d,rf,rh),tier in zip(st['base'],st['sources'],strict=True):
                full,body=sizes(idx[n],depth(n));want=slots.get(n,('disk',))[0] if t else 'disk'
                if (tier,d,rf,rh)!=(want,depth(n),full*(want=='disk'),body*(want!='gpu')):raise ValueError('weight prefix')
                f+=rf;b+=rh
            for pos in range(c):
                sz,sz2,_=check_queue(up[t+pos],position_queue(st['up'],32,c,pos));f+=sz;b+=sz2
            if not t:
                if st['down'] or len(st['groups'])!=32 or st['staging']!=[7344128,14684160]:raise ValueError('prompt')
                for layer,group in enumerate(st['groups']):
                    routes=down[:16,layer]
                    if any(len(np.unique(v))!=112 for v in routes):raise ValueError('repeated prompt leaf')
                    chosen=np.unique(routes).tolist();expected=[[0,12288],*ranges(chosen)]
                    transfers=group['copies'];n=len(chosen)*65536
                    if (group['layer']!=layer or group['reads']!=expected or transfers!=
                        [[65536+off,4096+off,min(112*65536,n-off)] for off in range(0,n,112*65536)]+
                        [[s*4096,0,4096] for s in range(16)]):raise ValueError('prompt union ranges')
                    f+=sum(z[1] for z in expected);b+=sum(z[2] for z in transfers)
            else:
                if len(st['native'])!=32 or len(st['down'])!=32:raise ValueError('queue layers')
                for l,(nr,rf,rh) in enumerate(st['down']):
                    spans=ranges(sorted(down[t,l].tolist()));native=st['native'][l];check_bill(native,spans,64)
                    if (nr,rf,rh)!=(1+len(spans),12288+112*65536,4096+112*65536):raise ValueError('down bill')
                    f+=rf;b+=rh;submits+=native['submit_calls'];reads+=native['cqes']
                if [f,b]!=[3737067520,4047249408]:raise ValueError('decode bill')
            bills.append([f,b])
        loss[i,k]=token_losses(logits[None],ids[row:row+1,1:])[0]
        results[key]=dict(prompt=bills[0],warm=bills[1],body_cqes=reads,submits=submits,
                          host_peak=r['host_peak'],reserved_peak=r['peak'])
    times=[times[j] for j in (0,1,3,2)]
    if (len(pins)!=4 or len(boots)!=1 or len(scopes)!=4 or any(a>=b for a,b in times)
        or any(a[1]>=b[0] for a,b in zip(times,times[1:]))):raise ValueError('unmatched sessions')
    qref=np.asarray(q['rows'])[list(ROWS),16:];vsq=100*np.expm1((loss[:,:,16:]-qref[:,None,:]).mean(axis=2))
    return dict(**contrast(loss,ref),q4_row_pct=vsq.tolist(),q4_pooled_pct=(100*np.expm1(
                (loss[:,:,16:]-qref[:,None,:]).mean(axis=(0,2)))).tolist(),results=results,pins=pins)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','transfer','manifest','panel','q4'):p.add_argument(key,type=Path)
    p.add_argument('pins',nargs=4);a=p.parse_args()
    print(json.dumps(audit(a.root,a.transfer,a.manifest,a.panel,a.q4,a.pins),sort_keys=True,allow_nan=False))
