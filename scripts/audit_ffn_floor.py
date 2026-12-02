"""Portable matched-development quality and independent selected-frame replay."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
import numpy as np
from audit_gate_table_dev import Q4
from audit_rank_budget import GPU,MANIFEST,read
from harpq.anchor_packets import frame_size
from harpq.ffn_floor import NAMES,ARMS,centroids,contrast,framed_bill,recover,select_rows
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.physical_cohort import PROMPT_DEV

FIT='39a029cc5c55b0e033ffc238ed880dc35aeaa38cc5299984d493fd13d6fbd183'
INPUT='d6d9a69308688ad2ad52c7c459f628fe6c33898af9588351b8276b373d0cef5c'

def load(path,pin,size):
    with np.load(BytesIO(bound_bytes(path,pin,size)),allow_pickle=False) as z:return {k:z[k] for k in z.files}

def scope(r):
    verify_admission(GPU,r['idle'])
    ev=dict(line.split() for line in r['events'].splitlines())
    if (r['gpu']!=GPU or not re.fullmatch(r'run-[\w-]+\.scope',r['scope']) or not 0<r['host_peak']<=4<<30
            or any(ev[k]!='0' for k in ('oom','oom_kill'))):raise ValueError('invalid scope')

def audit(root,meta,q4):
    ix=read(meta/'manifest.json',MANIFEST)['matrices']
    ids=np.load(BytesIO(bound_bytes(meta/'dev.npy',PROMPT_DEV,65536)),allow_pickle=False)
    q=read(q4,Q4);ctrl=np.array(q['rows'])
    if q['panel']!=PROMPT_DEV or sha256(ids[:,:64].astype('<i8').tobytes()).hexdigest()!=INPUT:raise ValueError('target mismatch')
    fit=read(root/'fit.json',FIT,3<<20)['matrices'];qual=root/'quality-run';phys=root/'physical-run'
    qp=sha256_file(qual/'result.json');r=read(qual/'result.json',qp);scope(r)
    if (set(fit)!=set(NAMES) or (r['fit'],r['inputs'],r['manifest'])!=(FIT,INPUT,MANIFEST) or
        set(r['routes'])!=set(ARMS) or set(r['pins'])!=set(ARMS) or r['reference_bytes']!={
            n:sum(m['size'][:2 if n in NAMES else 4]) for n,m in ix.items()}):raise ValueError('incomplete graph')
    losses={};result={};prices={};tops={}
    for arm,(_,rule) in ARMS.items():
        raw=load(qual/(arm+'.npz'),r['pins'][arm],16<<20)
        if set(raw)!={'lz','top','last','known'}:raise ValueError('unknown score arrays')
        # The complete final-position vocabulary also independently checks the blind label.
        a=raw['last'].astype('f8');m=a.max(1)
        if (not np.array_equal(raw['top'][:,-1],a.argmax(1)) or
                not np.allclose(raw['lz'][:,-1],m+np.log(np.exp(a-m[:,None]).sum(1)),rtol=0,atol=1e-10)):raise ValueError('blind logit check')
        loss=recover(raw,ids);losses[arm]=loss;tops[arm]=raw['top']
        if set(r['routes'][arm])!=set(NAMES):raise ValueError('incomplete FFN traversal')
        price=0
        for n in NAMES:
            rows,c=ix[n]['shape'];expected={'all':rows//128,'none':0}.get(rule,rows//512)
            k,v,h=r['routes'][arm][n]
            if (k!=expected or v!=framed_bill(128,c,list(range(k)),rows) or
                    (h is not None if rule in ('none','all') else not re.fullmatch('[0-9a-f]{64}',h))):
                raise ValueError('unregistered refinement count')
            price+=v
        prices[arm]=price;result[arm]=dict(vs_q4=contrast(loss,ctrl),ppl=float(np.exp(loss[:,16:].mean())),
                    optional_bytes_per_id=price)
    win=losses['energy-fit'];comparisons={arm:contrast(win,l) for arm,l in losses.items() if arm!='energy-fit'}
    # Per-window NLL is the unit for paired uncertainty; this panel was used for development.
    p=read(phys/'result.json',sha256_file(phys/'result.json'));scope(p)
    if p['quality']!=qp or p['scope']==r['scope'] or set(p['receipts'])!=set(NAMES):raise ValueError('wrong direct replay')
    ref=load(qual/'witness.npz',r['witness'],32<<20);act=load(phys/'replay.npz',p['data'],24<<20)
    if set(ref)!={f'{t}{i}' for t in 'xbyi' for i in range(96)} or set(act)!={f'{t}{i}' for t in 'by' for i in range(96)}:
        raise ValueError('incomplete physical outputs')
    total=base=extra=frames=different=0;rel=scaled=0.
    for i,n in enumerate(NAMES):
        rows,c=ix[n]['shape'];b=act[f'b{i}'];s=p['receipts'][n];choices=select_rows(b,'energy',i//3)
        if (fit[n]['c']!=centroids(fit[n]['terms']) or len(fit[n]['hashes'])!=rows//128 or
            fit[n]['bytes']!=sum(ix[n]['size'][:2]) or s['base']!=ix[n]['size'][0] or ref[f'x{i}'].shape!=(c,)):
            raise ValueError('fit or base acquisition mismatch')
        if select_rows(ref[f'b{i}'],'energy',i//3)!=ref[f'i{i}'].tolist():raise ValueError('invalid witness selector')
        different+=choices!=ref[f'i{i}'].tolist()
        size=frame_size(c,1);expected=[[j,j*size,size,fit[n]['hashes'][j][1]] for j in choices]
        charge=len(choices)*size
        if s['optional']!=expected or s['guest']<charge:raise ValueError('wrong guest-direct suffix reads')
        total+=charge;base+=s['base'];extra+=s['guest']-charge;frames+=len(choices)
        for t in 'by':
            x,y=act[f'{t}{i}'],ref[f'{t}{i}']
            if x.shape!=(rows,) or y.shape!=x.shape or x.dtype!='f4' or y.dtype!='f4' or not np.isfinite([x,y]).all():
                raise ValueError('invalid projected vectors')
            y=y.astype('f8');err=x-y
            rel=max(rel,float(np.linalg.norm(err)/max(np.linalg.norm(y),1e-30)))
            scaled=max(scaled,float(abs(err).max()/max(abs(y).max(),1)))
    if prices['energy-fit']!=total:raise ValueError('quality and physical bill differ')
    physical=dict(frames=frames,bytes=total,base=base,guest_extra=extra,sets_changed=different,rel=rel,scaled=scaled,
                  passed=not different and rel<=1e-5 and scaled<=2e-4)
    qc=result['energy-fit']['vs_q4']; passed=(qc['upper95_pct']<=1 and comparisons['static-fit']['upper95_nll']<0
                and total<=426000000 and physical['passed'])
    denom=losses['fit'][:,16:].mean()-losses['full'][:,16:].mean()
    return dict(arms=result,primary_comparisons=comparisons,physical=physical,advance=passed,
          q4_ppl=float(np.exp(ctrl[:,16:].mean())),fraction_fit_to_full_nll_gap_closed=(float((losses['fit'][:,16:].mean()-win[:,16:].mean())/denom) if denom>0 else None),
          quality_gpu_peak=r['gpu_peak'],quality_host_peak=r['host_peak'],physical_host_peak=p['host_peak'],
          calibration_bytes=sum(z['bytes'] for z in fit.values()),decode_top1_vs_full={k:int((v[:,16:]!=tops['full'][:,16:]).sum()) for k,v in tops.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','meta','q4'):p.add_argument(n,type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.meta,a.q4),sort_keys=True,allow_nan=False))
