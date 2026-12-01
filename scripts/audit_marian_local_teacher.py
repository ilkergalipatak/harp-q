"""Check all four arms against one text-free document/segment witness and archived controls."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_marian_bands import GPU,SEAL,read
from audit_marian_wmt_teacher import CAL,PANEL
from harpq.mixtral_wsl import verify_admission
from harpq.marian_local_parent import MODES,teacher_summary
from harpq.integrity import sha256_file
from budget_scope import save

TABLE='f7215efafb1bdfbce9bf262fd4824c277c1a74bb562148ac9dbdb0dd32020cec'
ORD={'static':'eb122bb78c81c9a8d1a5fbce5b5dffbe028ab1a54009bde91592f5edc5365832',
     'dynamic':'c1da8ed6f8e824baabe4f4f4d399b3b16b61372a1bb5b0a11886ca1d9582fe16'}

def witness(panel):
    rows=read(panel,PANEL)['rows']
    return dict(panel=PANEL,rows=[[x['id'],x['doc'],len(x['tgt'])] for x in rows])

def audit(root,pin,pins):
    w=read(root/'witness.json',pin);rows=w['rows']
    ids,docs,lens=map(list,zip(*rows,strict=True))
    if (w['panel']!=PANEL or len(set(ids))!=len(rows) or len(rows)!=256 or
        len(set(docs))!=170 or sum(lens)!=18215 or min(lens)<1):raise ValueError('panel')
    scores={};scopes=set();art={}
    for mode,rpin in zip(MODES,pins,strict=True):
        kind,arm=mode.split('-');p=root/mode
        r=read(p/'receipt.json',rpin);out=read(p/'result.json',r['result']);scopes.add(r['scope'])
        verify_admission(GPU,r['idle'])
        if (r['variant']!=mode or r['table']!=(TABLE if kind=='local' else None) or
            kind=='ordinary' and r['result']!=ORD[arm] or
            (out['arm'],out['device'],out['core'],out['cal'],out['panel'])!=(arm,GPU,SEAL,CAL,PANEL) or
            out['free_generation'] or out['streamed']):raise ValueError('worker or control mismatch')
        s=[]
        for row,ident,n in zip(out['rows'],ids,lens,strict=True):
            x=np.asarray(row['loss']);top=np.asarray(row['top1'])
            if (row['id']!=ident or x.shape!=(n,) or not np.isfinite(x).all() or x.min()<0 or
                top.shape!=(n,) or top.dtype.kind not in 'iu' or top.min()<0 or top.max()>=58101):
                raise ValueError('bad sentence')
            s.append(float(x.sum()))
        scores[mode]=s;art[mode]=r['result']
    if len(scopes)!=4:raise ValueError('reused transient scope')
    return dict(**teacher_summary(docs,lens,scores),targets=sum(lens),documents=len(set(docs)),panel=PANEL,
                table=TABLE,witness=pin,receipts=pins,results=art)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='cmd',required=True)
    w=s.add_parser('witness');w.add_argument('panel',type=Path);w.add_argument('out',type=Path)
    a=s.add_parser('audit');a.add_argument('root',type=Path);a.add_argument('pin');a.add_argument('pins',nargs=4)
    x=p.parse_args()
    if x.cmd=='witness':save(x.out,witness(x.panel));print(sha256_file(x.out))
    else:print(json.dumps(audit(x.root,x.pin,x.pins),sort_keys=True,allow_nan=False))
