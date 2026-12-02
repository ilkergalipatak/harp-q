"""Portable first-token audit. No checkpoints, reserve documents or CUDA required."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np

from audit_fallback_decode_queue import arrays,read
from audit_fallback_history import GPU,verify_admission
from harpq.down_generation import DOWNS
from harpq.lazy_experts import bound_bytes
from harpq.qsmall import admission_limits
from harpq.sidecar_admission import MISTRAL_BYTES
from study_mistral_admission import CAT,MODE,ORDER

DONOR='0fecdd7eee38c7654f12b6d3ea610939203d53b1d29126daec94683374a970c5'


def audit(root,old,pins,install,fallback,gold,*,timed):
    donor=read(old/'result.json',DONOR,8<<20);ref=arrays(old,donor)
    count=len(DOWNS);total=count*MISTRAL_BYTES
    if read(root/'install.json',install)!=dict(catalog=CAT,files=sorted(DOWNS),scanned=total):
        raise ValueError('not the registered installation')
    cases=[('healthy','selected'),('missing','selected'),('corrupt','selected')]
    if timed:cases.extend((f'p{j}',mode) for j,mode in enumerate(ORDER))
    periods={};seen=set();last=0
    for (key,mode),pin in zip(cases,pins,strict=True):
        loc=root/key;path=loc/MODE;c=read(loc/'client.json',pin)
        missing=key=='missing';bad=key=='corrupt';period=key.startswith('p')
        if (c['mode']!=mode or not last<c['start']<c['end'] or c['scan_ns']<=0 or
                c['files']!=count-missing or c['scanned']!=(total if mode=='whole' else 0) or
                c['pages']!=(total//4096 if period else None) or period and c['scan_guest']<0):
            raise ValueError('cold state or preflight mismatch')
        last=c['end'];log=bound_bytes(loc/'client.log',c['log'],1<<20).splitlines()
        emits=[int(l.split()[1]) for l in log if l.startswith(b'HARPQ_FIRST_ID ')]
        if bad:
            if (not c['rc'] or c['result'] is not None or c['tokens'] or emits or
                    not any(b'incorrect selected band bytes' in l for l in log)):raise ValueError('corruption not contained')
            continue
        r=read(path/'result.json',c['result'],8<<20);a=arrays(path,r);verify_admission(GPU,r['idle'])
        token,recv=c['tokens'][0]
        if (len(c['tokens'])!=1 or c['rc'] or emits!=[token] or
                not c['start']<r['begin']<r['emit']<=recv<c['end'] or not r['emit']<r['end']<c['end'] or
                r['scope'] in seen or not r['scope'].startswith('run-') or r['arm']!=MODE or
                (r['host_limit'],r['swap_limit'],r['allocator_limit'])!=(2<<30,0,admission_limits(2)[2]) or
                not 0<r['host_peak']<=r['host_limit'] or not 0<r['peak']<=r['allocator_limit'] or
                any(r['events'][k]!='0' for k in ('oom','oom_kill')) or
                any(r[k]!=donor[k] for k in ('gpu','boot','slots','pool','shared_file','shared_device','kernel','catalog','table','table_h2d'))):
            raise ValueError('wrong process, budget, placement or IPC timing')
        seen.add(r['scope'])
        for k,w in ref.items():
            w=w[:16];v=a[k]
            if (w.shape!=v.shape or w.dtype!=v.dtype or (not missing or k!='logits') and w.tobytes()!=v.tobytes()):
                raise ValueError('prompt content differs: '+k)
        pred=a['logits'].argmax(1).tolist()
        if (not np.isfinite(a['logits']).all() or r['predictions']!=pred or token!=r['first_id'] or token!=pred[-1]
                or r['inputs']!=donor['inputs'][:16]):raise ValueError('not the first live token')
        s,=r['steps'];target=donor['steps'][0]
        if any(s[k]!=target[k] for k in ('start','kv','count','row','up','base','sources','down','staging')):
            raise ValueError('wrong prompt charges')
        if s['groups']!=(target['groups'] if not missing else [*target['groups'][:31],dict(layer=31,reads=[],copies=[],absent=True)]):
            raise ValueError('wrong actual selected reads or uploads')
        if missing:
            witness=read(root/'fallback.json',fallback)
            with np.load(BytesIO(bound_bytes(path/'gap.npz',r['gap'],2<<20)),allow_pickle=False) as z:
                if set(z.files)!={'x31','y31'} or z['x31'].shape!=(16,14336):raise ValueError('wrong activation')
                y=z['y31']
            want=np.load(BytesIO(bound_bytes(root/'fallback-gold.npy',gold,1<<20)),allow_pickle=False)
            err=np.abs(y-want)
            if (y.shape!=(16,4096) or want.shape!=y.shape or y.dtype!=np.float32 or want.dtype!=np.float64
                    or witness!=dict(scalars=y.size,gap=r['gap'],result=r['out'],max_abs=float(err.max()),
                    max_normalized=float((err/(.0002+.0002*abs(want))).max()))
                    or not np.allclose(y,want,rtol=2e-4,atol=2e-4)):raise ValueError('base-only projection mismatch')
        down_file=sum(size for group in s['groups'] for _,size in group['reads'])
        periods[key]=dict(id=token,ttft_ms=(recv-c['start'])/1e6,scan_ms=c['scan_ns']/1e6,
            scan_file=c['scanned'],scan_guest=c.get('scan_guest'),prompt_ms=s['ns']/1e6,
            down_file=down_file,weight_h2d_down=sum(size for g in s['groups'] for _,_,size in g['copies']),
            host_peak=r['host_peak'],reserved_peak=r['peak'])
    ratios=[]
    if timed:
        for j in range(0,len(ORDER),2):
            pair={ORDER[i]:periods[f'p{i}']['ttft_ms'] for i in (j,j+1)}
            ratios.append(100*(pair['selected']/pair['whole']-1))
    return dict(cases=periods,paired_pct=ratios,internal_speed_gate=all(v<=-5 for v in ratios) if timed else None,
                fallback=read(root/'fallback.json',fallback),pins=pins,donor=DONOR,install=install,gold=gold)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    for k in ('install','fallback','gold'):p.add_argument(k)
    p.add_argument('pins',nargs='+');p.add_argument('--timed',action='store_true');a=p.parse_args()
    print(json.dumps(audit(a.root,a.old,a.pins,a.install,a.fallback,a.gold,timed=a.timed),sort_keys=True,allow_nan=False))
