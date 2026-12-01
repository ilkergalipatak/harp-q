"""Reprice all nine full-model histories, validate each native completion and reduce clocks."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_fallback_history import GPU,admission_limits,check_queue,position_queue,read,bound_bytes,verify_admission
from harpq.decode_queue import ORDERS,decision
from harpq.mc1_band_queue_receipts import check_bill,ranges

PINS={'learned':'6f8695390523fffb0d4b246d3556c70371071817c9d6349958be013426903057',
      'full':'6e001a6aa857f2d1ad99506c8f65262d60beda314962211fb8f1d35b0c436c40'}
GROUP='258295193ceb858a47771a018c432375e66b20d1f4b13ce531de34bf956a1787'
RING='116e2afd504abe317d17b13b9ed04b68e99d29a7478741b697ad0f7e11c56c3e'
WARM={'learned':[3737067520,4047249408],'full':[3975749632,4281999360]}
PROMPT={'learned':[6382092288,6259539968],'full':[6386483200,6258032640]}


def arrays(path,r):
    with np.load(BytesIO(bound_bytes(path/'outputs.npz',r['out'],32<<20)),allow_pickle=False) as z:
        return {k:z[k] for k in ('logits','up','down')}


def audit(history,root,pins):
    refs={};arr={}
    for k,p in PINS.items():
        path=history/'runs'/k;refs[k]=read(path/'result.json',p,8<<20);arr[k]=arrays(path,refs[k])
    group=read(history/'prompt-union-v1/runs/learned-prompt-union/result.json',GROUP,8<<20)['steps'][0]
    clock=0;scopes=set();blocks=[];ix=0
    if len(pins)!=9:raise ValueError('need ordered pins')
    for b,order in enumerate(ORDERS,1):
        block={}
        for arm in order:
            k='full' if arm=='full' else 'learned';q=arm=='queue';source=refs[k];path=root/f'b{b}'/('decode-'+arm)
            r=read(path/'result.json',pins[ix],8<<20);ix+=1;verify_admission(GPU,r['idle'])
            if (not clock<r['begin']<r['end'] or r['scope'] in scopes or
                any(r[z]!=source[z] for z in ('boot','gpu','kernel','catalog','table','table_h2d','pool','slots','shared_file','shared_device')) or
                r['gpu']!=GPU or r['arm']!='decode-'+arm or r['ring']!=(RING if q else None) or
                r['inputs']!=source['inputs'][:24] or r['predictions']!=source['predictions'][:24] or
                any(r['events'][z]!='0' for z in ('oom','oom_kill')) or not 0<r['host_peak']<=2<<30 or
                not 0<r['peak']<=admission_limits(2)[2]):raise ValueError('scope/placement or chronology')
            clock=r['end'];scopes.add(r['scope']);a=arrays(path,r)
            for z in a:
                ref=arr[k][z][:24]
                if (a[z].dtype!=ref.dtype or a[z].shape!=ref.shape or a[z].tobytes()!=ref.tobytes()):
                    raise ValueError('changed '+z)
            wall=[];cost=[];ph=[];seq=submit=0
            for step,(t,st) in enumerate(zip([0,*range(16,24)],r['steps'],strict=True)):
                donor=source['steps'][step];c=1 if t else 16
                if (any(st[z]!=donor[z] for z in ('row','base','sources','start','count','kv')) or
                    st['ns']<=0 or st['guest']<0 or len(st['base'])!=224):raise ValueError('nonmatching forward')
                file=h2d=st['row']
                for _,_,f,h in st['base']:file+=f;h2d+=h
                for j in range(c):
                    f,h,_=check_queue(a['up'][t+j],position_queue(st['up'],32,c,j));file+=f;h2d+=h
                if not t and k=='learned':
                    if st['groups']!=group['groups'] or st['staging']!=group['staging'] or st['down']:
                        raise ValueError('changed prompt')
                    for g in st['groups']:
                        file+=sum(x[1] for x in g['reads']);h2d+=sum(x[2] for x in g['copies'])
                elif k=='learned':
                    stats=np.zeros(6)
                    for i,(bill,phase) in enumerate(zip(st['down'],st['phases'],strict=True)):
                        routes=sorted(a['down'][t,i].tolist());spans=ranges(routes)
                        f=12288+sum(sz for _,sz in spans);h=4096+112*65536
                        j,host,dma,gemv,native=phase;fields=('metadata','bodies','verify','packing')
                        if (len(routes)!=112 or bill!=[1+len(spans),f,h] or j!=i or set(host)!=set(fields)
                            or any(type(host[x])!=int or host[x]<0 for x in fields)
                            or not all(np.isfinite(y) and y>=0 for y in (dma,gemv))):
                            raise ValueError('physical decode receipts')
                        if q:check_bill(native,spans,64)
                        elif native is not None:raise ValueError('unexpected ring')
                        file+=f;h2d+=h
                        stats+=np.array([*(host[x]/1e6 for x in fields),dma,gemv])
                        if t>=18:seq+=len(spans);submit+=native['submit_calls'] if q else len(spans)
                    if len(st['down'])!=32 or stats[:4].sum()>st['ns']/1e6:raise ValueError('phase coverage')
                    if t>=18:ph.append(stats)
                elif st['down'] or 'phases' in st:raise ValueError('unexpected selective receipt')
                if [file,h2d]!=(WARM if t else PROMPT)[k]:raise ValueError('byte reconciliation')
                if t>=18:wall.append(st['ns']/1e6);cost.append([file,h2d])
            if len(wall)!=6:raise ValueError('measured tokens')
            block[arm]=dict(mean=float(np.mean(wall)),p95=float(np.percentile(wall,95)),tokens_ms=wall,
                mean_phases_ms=(np.mean(ph,axis=0).tolist() if ph else None),body_ranges=seq,body_submits=submit,
                file_h2d_per_token=cost[0],host_peak=r['host_peak'],reserved_peak=r['peak'])
        blocks.append(block)
    return dict(blocks=blocks,gate=decision(blocks),pins=pins,positions_per_scope=24,checked_logits=9*24*32000,
                phases=['metadata','bodies','verify','packing','h2d_event','gemv_event'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('history',type=Path);p.add_argument('root',type=Path)
    p.add_argument('pins',nargs=9);a=p.parse_args()
    print(json.dumps(audit(a.history,a.root,a.pins),sort_keys=True,allow_nan=False))
