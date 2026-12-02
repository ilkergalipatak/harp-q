"""Portable audit against immutable queued-V4 receipts on the same 22 positions."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_live_funded import check
from audit_v4_reuse_physical import stats
from harpq.channel_bands import LEAF
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import verify_admission

OLD={2:'fccfaf9f1f094cbc344fb4fb273007c9396d2bc6f8c906cbf41ba4c3769df9a4',
     4:'86850d8a23ec30b3df489f05b860ce300ceccf152ba2e80b554f0d8d70638fe9'}


def audit(d,old,include_auth):
    cells={};scopes=set()
    for g in (2,4):
        b=old/f'reuse-ring-a-{g}-1/data/result.json';check(sha256_file(b)==OLD[g],'wrong historical queue')
        ref=json.loads(b.read_text());scopes.add(ref['scope'])
        tags=[f'dma-{m}-{w}' for w in 'ab' for m in ('blocking','ordered','overlap')]+['dma-witness-a']
        if include_auth:tags += [f'auth-{m}-{w}' for w in 'ab' for m in (('p',4,1) if g==4 else ('p',4))]
        for tag in tags:
            kind,mode,_=tag.split('-');p=d/f'reuse-{tag}-{g}-1/data'
            o=json.loads((p/'result.json').read_text());verify_admission(o['gpu'],o['idle'])
            check(o['scope'] not in scopes and o['scope'].startswith('run-'),'shared scope');scopes.add(o['scope'])
            check(all(o[k]==ref[k] for k in ('scores','traces','ids','hot','bank','kernel','cache','gib',
                  'gpu','pool','cap','frame_bytes','index_bytes')) and sha256_file(p/'scores.npy')==o['scores'],'changed graph')
            ev=dict(x.split() for x in o['events'].splitlines())
            check(ev['oom']==ev['oom_kill']=='0' and 0<o['host_peak']<=g<<30 and
                  0<o['reserved']<=o['cap'] and len(o['steps'])==22,'scope failure')
            ns=[];over=[];h2d=[];guests=[]
            for i,(s,q,groups) in enumerate(zip(o['steps'],ref['steps'],ref['traces'],strict=True)):
                check(s['ns']>0 and all(q[k]==s[k] for k in ('valid','parents','gate_calls')) and
                      (i<16 or s['proc']==q['proc']),'different traffic')
                for (bill,h,fail),(v,pin,err) in zip(s['ring'],q['ring'],strict=True):
                    check(h==pin and not fail and not err and bill[2]==bill[4]==v[4] and bill[5]==v[5],
                          'queue receipt drift')
                m='overlap' if kind=='auth' else mode
                if m=='blocking':check('parent_dma' not in s,'not blocking')
                else:
                    label,fences=s['parent_dma']
                    check(label==m and len(fences)==(0 if m=='ordered' else 64),'wrong fence count')
                    if m=='witness':
                        check(all(type(a)==type(b)==bool and not (a and not b) for a,b in fences),'impossible event sequence')
                        if i>=16:over.extend(fences)
                    else:check(all(k is None for k in fences),'unexpected probe')
                if kind=='auth' and mode!='p':
                    workers,raw=s['frame_auth']
                    check(workers==int(mode) and len(raw)==len(groups)==64 and all(type(z) is int and z*LEAF==r[4]
                          for z,r in zip(raw,groups,strict=True)),'incomplete batch verification')
                else:check('frame_auth' not in s,'not reference verifier')
                if i>=16:
                    ns.append(s['ns']);guests.append(s['proc'])
                    h2d.append(s['parents'][1]+8192+sum(r[5]+r[6] for r in groups)+s['gate_calls']*14336*4)
            row=dict(ms=stats(ns),mean_guest=float(np.mean(guests)),h2d=sorted(set(h2d)),
                     host_peak=o['host_peak'],reserved=o['reserved'])
            if over:row['event_counts']=[len(over),sum(not a for a,b in over),sum(not a and b for a,b in over)]
            cells[f'{g}-{tag}']=row
    gains={};gates={}
    for g in (2,4):
        for label,inc,control in [('dma','dma-overlap','dma-blocking'),('order','dma-ordered','dma-blocking'),
                      ('async_vs_ordered','dma-overlap','dma-ordered')]+(
                      [('auth','auth-4','auth-p')]+([('threads','auth-4','auth-1')] if g==4 else []) if include_auth else []):
            key=f'{g}-{label}'
            gains[key]=[(1-np.array(cells[f'{g}-{inc}-{w}']['ms'])/cells[f'{g}-{control}-{w}']['ms']).tolist() for w in 'ab']
            gates[key]=bool(np.min(gains[key])>=.10)
    return dict(cells=cells,reductions=gains,gates=gates)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('old',type=Path)
    p.add_argument('--auth',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    raw=json.dumps(audit(a.root,a.old,a.auth),sort_keys=True,indent=2,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(raw+'\n')
    print(raw)
