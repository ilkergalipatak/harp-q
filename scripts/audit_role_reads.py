"""Reconstruct both role-wise purchase plans and check guest I/O, including missing files."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_ffn_floor import load,scope
from audit_live_funded import check
from audit_split_purchase import audit as coarse_audit,phase_proof
from audit_subband32 import audit as fine_audit,SUB
from audit_w2_first import evaluate
from harpq.integrity import sha256_file
from harpq.mistral_quality import token_losses
from harpq.split_purchase import ARMS as COARSE
from harpq.subband32 import ARMS as FINE


def audit(d,prior,raw=False):
    coarse=coarse_audit(d,prior,True,True);fine=fine_audit(d,prior,True)
    read=lambda p:json.loads((p/'result.json').read_text())
    scopes=set();out={}
    for p in ('split-screen','split-confirm','split-q4','sub-screen','sub-confirm','sub-q4','sub-pack'):
        s=read(d/p)['scope'];check(s not in scopes,'reused scope');scopes.add(s)
    for mode,choice,arms,ng,up,dn,cold,panel in (
            ('split',coarse['choice'],COARSE,112,143360,143360,1077022720,'panel'),
            ('sub',fine['choice'],FINE,448,36864,45056,1078857728,'panel-d')):
        q,two=arms[choice];check(two,'not two-pass');pp=d/(mode+'-proof');conf=read(d/(mode+'-confirm'))
        pr=phase_proof(pp,conf,choice,scopes);pin=sha256_file(pp/'result.json')
        if mode=='sub':check(pr['sub_bank']==conf['sub_bank']==SUB,'wrong fine bank')
        w=load(pp/'witness.npz',pr['witness'],8<<20);stride=up+3*dn
        if raw:
            external=d/(mode+'-q4');ref=read(external);ids=np.load(d/panel/'targets.npy',allow_pickle=False)
            losses=evaluate(external,'q4',ref['output'],ids)[0]
            for j,(_,digest,_) in zip((0,32),ref['parts'],strict=True):
                p=external/f'part{j}.f32'
                check(p.stat().st_size==32*64*32000*4 and sha256_file(p)==digest,'raw external identity')
                mat=np.memmap(p,mode='r',dtype='<f4',shape=(32,64,32000))
                check(np.allclose(token_losses(mat,ids[j:j+32,1:]),losses[j:j+32],rtol=0,atol=1e-12),'raw external NLL')
        for end in ('direct','faults','missing'):
            tag=mode+'-'+end;o=read(d/tag);scope(o);fault=end!='direct';missing=end=='missing'
            check(o['scope'] not in scopes and (o['proof'],o['arm'],o['cold'],o['faults'],o.get('missing',False))==
                  (pin,choice,cold,fault,missing) and set(o['rows'])=={str(i) for i in range(32)},'wrong replay')
            scopes.add(o['scope']);bill=count=admit=changed=tail=0;errs=[]
            for i in range(32):
                k=f'L{i:02d}_';row=o['rows'][str(i)];badup=fault and i==0;baddn=fault and i==17
                normal=w[k+choice+'_rd'];rd=w[k+'fault_rd'] if badup else normal;ru=w[k+choice+'_ru']
                tails=[]
                for key,rr,cut in [('ru',ru,q[0]),('rd',rd,q[1])]:
                    a=row[key];check(sorted(a)==list(range(ng)) and sorted(rr)==list(range(ng)) and a[:cut]==rr[:cut].tolist(),
                                     'different ordered paid rank')
                    tails.append(int(np.count_nonzero(a!=rr)))
                check(tails==row.get('unpaid_rank_differences',[0,0]),'unreported tail differences');tail+=sum(tails)
                depth=lambda r:sum(np.isin(np.arange(ng),r[:lim]).astype(int) for lim in q[1:])
                depths=depth(rd);changed+=int(np.sum(depths!=depth(normal)))
                expected=[[int(j)*stride,up,0 if badup and missing else up,not badup] for j in sorted(ru[:q[0]])]
                for j in np.flatnonzero(depths):
                    size=int(depths[j])*dn;expected.append([int(j)*stride+up,size,0 if baddn and missing else size,not baddn])
                check(row['calls']==expected and len(row['errors'])==2 and all(0<=e<2e-5 for e in row['errors']),
                      'different read, admission, charge or projection')
                count+=len(expected);bill+=sum(x[2] for x in expected);admit+=sum(x[3] for x in expected);errs+=row['errors']
            check(count==32*(q[0]+q[1]) and admit==count-int(fault)*(q[0]+q[1]) and
                  bill==422051840-int(missing)*(up*q[0]+dn*sum(q[1:])),'wrong cumulative bill')
            out[tag]=dict(calls=count,admitted=admit,optional_bytes=bill,cold_bytes=cold,max_rel_l2=max(errs),
                          changed_down_group_depths_after_fault=changed,unpaid_rank_differences=tail)
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('prior',type=Path)
    p.add_argument('--raw',action='store_true');p.add_argument('--out',type=Path);a=p.parse_args()
    result=json.dumps(audit(a.root,a.prior,a.raw),indent=2,sort_keys=True,allow_nan=False)
    if a.out:
        with a.out.open('x') as f:f.write(result+'\n')
    print(result)
