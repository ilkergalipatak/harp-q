"""Portable reprice of component clocks and W6/30 live placement (these are not V4 live PPL)."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from audit_live_funded import check, check_scope
from audit_wide_live import KERNEL as WIDE, compare_route
from bench_v4_host_gate import BANK, CATALOG, CRC, GPU, KERNEL, RAM, WITNESS, B, C, R
from harpq.channel_bands import LEAF
from harpq.funded_cost import paired_clock
from harpq.funded_live import compare_logits
from harpq.host_gate_placement import HOST_LIB
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission
from harpq.w2_first import size
from harpq.wide_live import CAPACITY
from harpq.v4_host_io import offsets


def micro(rec, g, seen):
    n = min(32,RAM[g]//B)
    check([rec[k] for k in ('format','gpu','gib','pool','layers','pins')]==[
        'v4-host-gate-1',GPU,g,RAM[g],n,[BANK,CATALOG,KERNEL,CRC,WITNESS,HOST_LIB]],'component identity')
    verify_admission(GPU,rec['idle'])
    events=dict(v.split() for v in rec['events'].splitlines())
    check(rec['scope'].startswith('run-') and rec['scope'] not in seen and
          rec['host_weight_bytes']==n*B<=rec['host_peak']<=g<<30 and
          rec['device_payload_bytes']==B+4*C*n+4*R and events['oom']==events['oom_kill']=='0','memory')
    seen.add(rec['scope'])
    check(rec['admission']==[[2,R//128*(size(C,'g0')+size(C,'t1')),B]]*n and
          rec['bytes_per_pass']==dict(gpu_h2d=n*B,cpu_h2d=n*4*R,cpu_d2h=n*4*C),'admission/traffic')
    err=np.asarray(rec['errors'])
    check(err.shape==(n,5) and np.isfinite(err).all() and err.min()>=0 and err.max()<=2e-5,'parity')
    order=[[t,p,a] for t in (8,16) for p in range(-2,12) for a in (('cpu','gpu') if p%2==0 else ('gpu','cpu'))]
    check([z[:3] for z in rec['clocks']]==order and all(type(z[3])==int and z[3]>0 for z in rec['clocks']),'clock order')
    data={}
    for t in (8,16):
        stats=[]
        for arm in ('gpu','cpu'):
            times=np.array([ns/1e6 for tt,p,a,ns in rec['clocks'] if tt==t and p>=0 and a==arm])
            stats.append(np.array([times.mean(),np.quantile(times,.95,method='inverted_cdf')]))
        old,new=stats
        data[t]=dict(gpu_ms=old.tolist(),cpu_ms=new.tolist(),reduction=(1-new/old).tolist(),
                     passes=bool((new<=.9*old).all() and (g!=4 or new[0]<51.635)))
    parts=np.array(rec['breakdown'])
    check(parts.shape==(3,5) and (parts>0).all(),'timing parts')
    return dict(threads=data,parts_ms=(parts.mean(0)/1e6).tolist(),error=err.max(0).tolist(),
                layers=n,net_h2d_avoided=n*(B-4*R),added_d2h=n*4*C,host_peak=rec['host_peak'])


def live(root, wide, g, seen, prefix):
    op=wide/'oracle/reference.npz'
    check(sha256_file(op)=='9840f9e5ddc0cb3ef79e9e949913b486d5761c1ff6675e64ab69ee00bfea42a2','oracle')
    with np.load(op,allow_pickle=False) as f:
        oracle,ranks=f['logits'][0],f['routes'][0]
    n=11 if g==2 else 32
    cells={};bits={};scores={};stats={}
    for arm in ('gpu','cpu'):
        path=root/f'{prefix}host-gate-live-{g}-{arm}'
        x=json.loads((path/'result.json').read_text());check_scope(x,seen)
        check((x['gate_arm'],x['host_kernel'],x['gate_slots'],x['gib'],x['row'],x['arm'],x['mode'],x['kernel'])==
              (arm,HOST_LIB,[f'model.layers.{i}.mlp.gate_proj' for i in range(n)],g,0,'wide30','plain',WIDE),'live identity')
        check(0<x['host_peak']<=g<<30 and 0<x['reserved']<=x['cap']==1728<<20 and
              len(x['routes'])==len(x['steps'])==27 and x['embedding']==27*8192 and
              sha256_file(path/'scores.npy')==x['output'],'live envelope/horizon')
        y=np.load(path/'scores.npy',allow_pickle=False)
        stats[arm]=compare_logits(y,oracle,x['tokens'],x['generated'])
        changes=np.zeros(3,int)
        for j,(step,trace) in enumerate(zip(x['steps'],x['routes'],strict=True)):
            h=n if arm=='cpu' and j else 0
            check(len(trace)==32 and step['gate_calls_d2h_h2d']==[h,4*C*h,4*R*h] and
                  step['child']==[32*92*LEAF,32*CAPACITY,7168] and step['row']==8192 and
                  step['proc_read']>=step['parents'][0]+step['child'][0]+step['row'],'position bill')
            for i,entry in enumerate(trace):
                check((entry['layer'],entry['faults'],entry['read'],entry['h2d'],entry['slot_bytes'])==
                      (i,[],92*LEAF,CAPACITY,224),'purchase bill')
                changes+=compare_route(entry['ids'],ranks[j,i].tolist())
        stats[arm]['changed_selected_deep_order']=changes.tolist()
        cells[arm]=x;scores[arm]=y
        bits[arm]=[s['ns'] for s in x['steps'][16:]]
    a,b=cells['gpu'],cells['cpu']
    check(all(a[k]==b[k] for k in ('tokens','generated','cold','shared_bytes','cache_bytes','staging','prompt')),
          'mismatched control, placement or histories')
    # Bind self-fed histories to the independent oracle rather than just matching predictions.
    hp=wide/'wide-0-4/result.json'
    check(sha256_file(hp)=='5ec6e12d0a6d9266beef790bfbd7ddff656d0b388671eded78da2a488d26a038','historic request')
    historic=json.loads(hp.read_text())
    check(a['tokens']==historic['tokens'] and a['generated']==historic['generated'],'wrong oracle history')
    pair=compare_logits(scores['cpu'],scores['gpu'],b['tokens'],b['generated'])
    for j,(u,v) in enumerate(zip(a['steps'],b['steps'],strict=True)):
        check(u['parents'][0]==v['parents'][0] and u['parents'][1]-v['parents'][1]==(n*B if j else 0)
              and u['child']==v['child'],'parent/child accounting drift')
    q=paired_clock(bits['gpu'],bits['cpu'])
    out={}
    for arm,x in cells.items():
        steps=x['steps'][16:]
        traffic=[s['parents'][1]+s['child'][1]+s['child'][2]+s['row']+s['gate_calls_d2h_h2d'][2] for s in steps]
        out[arm]=dict(h2d_range=[min(traffic),max(traffic)],d2h_gate=steps[0]['gate_calls_d2h_h2d'][1],
                      guest_range=[min(s['proc_read'] for s in steps),max(s['proc_read'] for s in steps)],
                      reserved=x['reserved'],host_peak=x['host_peak'])
    return dict(clocks=q,oracle=stats,pair=pair,resources=out,cache=a['cache_bytes'],tokens=a['generated'],
                functional_pass=all(z['pass'] and z['changed_selected_deep_order'][:2]==[0,0] for z in stats.values()) and pair['pass'])


def storage(root,trace,seen):
    check(sha256_file(trace)=='81b95776c3d029369aedd3109023da38df6103e875476cea561944596412b5ae','V4 trace')
    ts=json.loads(trace.read_text())['rows'];expected=[]
    for i in range(32):
        r=ts[str(i)];reqs=offsets(r['ru'],r['rd'])
        check(reqs==r['calls'],'ranks vs actual V4 reads')
        expected.extend([[f'L{i:02d}',off//LEAF,sz] for off,sz,_,_ in reqs])
    rows={1:[],8:[]};identity=None
    for name,lanes in [('a-1',1),('b-8',8),('c-8',8),('d-1',1)]:
        o=json.loads((root/f'host-gate-v4-io/{name}.json').read_text())
        check(o['scope'].startswith('run-') and o['scope'] not in seen and o['swap']==0 and
              o['host_gib']==4 and 0<o['peak']<=4<<30 and o['events']['oom']==o['events']['oom_kill']=='0'
              and o['lanes']==lanes and o['chunk']==2<<20,'I/O scope')
        seen.add(o['scope'])
        files=o['files'];check([z[:3] for z in files]==expected and
              all(re.fullmatch(r'[0-9a-f]{64}',z[3]) for z in files) and
              (identity is None or identity==files),'I/O files')
        identity=files
        check(len(o['sweeps'])==6 and all(s['calls']==2560 and s['bytes']==s['guest']==422051840 and
              s['ns']>0 for s in o['sweeps']),'I/O charge')
        rows[lanes].extend(s['ns']/1e6 for s in o['sweeps'][1:])
    return {k:dict(mean_ms=float(np.mean(a)),p95_ms=float(np.quantile(a,.95)),best_ms=min(a),
                   best_gb_s=422051840/min(a)/1e6) for k,a in rows.items()}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('--wide',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--include-pilot',action='store_true');p.add_argument('--trace',type=Path);a=p.parse_args()
    seen=set();rec={g:micro(json.loads((a.root/f'gate-host-s1/{g}/result.json').read_text()),g,seen) for g in (2,4)}
    doc=dict(component=rec,component_pass=all(z['threads'][8]['passes'] for z in rec.values()))
    if a.wide:
        doc['live']={g:live(a.root,a.wide,g,seen,'clean-') for g in (2,4)}
        doc['live_pass']=all(z['functional_pass'] and z['clocks']['passes'] for z in doc['live'].values())
        if a.include_pilot:
            doc['pilot']={g:live(a.root,a.wide,g,seen,'') for g in (2,4)}
    if a.trace:doc['v4_optional_storage']=storage(a.root,a.trace,seen)
    raw=json.dumps(doc,indent=2,allow_nan=False,sort_keys=True)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
