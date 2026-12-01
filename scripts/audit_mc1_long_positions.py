"""Reconcile the previous 64-wide quality evidence with the independently scored 16-wide panel."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_down_cell_external import PACK
from audit_mc1_static_external import PRIOR_SCORES, identical
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,verify_admission
from audit_mistral_window_risk import QUALITY_PINS
from audit_qlayer import check_external
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mc1_deployment32 import ROWS
from harpq.mc1_long_positions import contrast,disclose
from harpq.qconfirm import locked_panel


def job(work,previous,key,j,prior_pins,newpin):
    name=f'{key}-{j}-cells/result.json'
    old=read(previous/name,prior_pins[name])
    v=json.loads(bound_bytes(work/f'{key}-{j}-targets/result.json',newpin,1<<20))
    require({k:v[k] for k in ('pack','original','map','mode','role','external','chunk','panel','gpu')}==
            {k:old[k] for k in ('pack','original','map','mode','role','external','chunk','panel','gpu')})
    require((v['pack'],v['gpu'],v['mode'],v['role'],v['external'],v['chunk'])==(PACK,GPU,'cells','down',key,j))
    require(v['scope'].startswith('run-') and v['boot']==old['boot'] and 0<v['peak']<=4<<30)
    ev=dict(k.split() for k in v['events'].splitlines());require(ev['oom']==ev['oom_kill']=='0')
    verify_admission(GPU,v['idle']);identical(v,old)
    return disclose(v['target_losses'],old['windows']['micro']),v['scope']


def raw_q4(confirm):
    out={}
    for key,name,root in [('wiki','wikitext',confirm),('play','shakespeare',confirm/'second-source-score-v1')]:
        quality=read(root/'quality.json',QUALITY_PINS[name])
        f=locked_panel(root/'panels/seal.json',quality['seal'] if key=='play' else None)
        ids=np.load(BytesIO(bound_bytes(root/'panels/ids.npy',f['panel'],1<<20)),allow_pickle=False)
        require(ids.shape==(512,65) and ids.dtype==np.int64 and f['panel']==quality['panel'])
        all_rows=[]
        for j,rows in enumerate(np.split(ids,8)):
            d=root/f'external-{j}';ext=read(d/'result.json',quality['pins'][2*j])
            chunk=np.load(BytesIO(bound_bytes(root/'panels'/f'chunk-{j}.npy',f['chunks'][j],65536)),allow_pickle=False)
            require(np.array_equal(chunk,rows));target=[]
            means=check_external(d,ext,chunk,f['chunks'][j],True,target_rows=target)
            disclose(target,means);all_rows.extend(target)
        out[key]=all_rows
    return out


def compare(work,previous,physical,ppin,pin,qpin):
    p=json.loads(bound_bytes(physical,ppin,8<<20));pins=ledger(work/'workers.sha256',pin)
    old=ledger(previous/'scores.sha256',PRIOR_SCORES)
    q4=json.loads(bound_bytes(work/'q4-losses.json',qpin,2<<20))
    scopes=set();out={};require(set(pins)=={f'{k}-{j}-targets/result.json' for k in ('wiki','play') for j in range(8)})
    for k in ('wiki','play'):
        current=[]
        for j in range(8):
            a,scope=job(work,previous,k,j,old,pins[f'{k}-{j}-targets/result.json'])
            require(scope not in scopes);scopes.add(scope);current.append(a)
        short=[p['periods'][f'g2-d{r:03}-{k}'] for r in ROWS]
        out[k]=contrast(np.vstack(current),q4[k],[x['nll'] for x in short],[x['q4_nll'] for x in short])
        require(abs(out[k]['bridge']['physical']-p['summary'][k]['mean'])<1e-12)
    return dict(sources=out,old_ledger=PRIOR_SCORES,physical=ppin,q4=qpin,workers=pin,scopes=len(scopes),timing=False)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);sp=ap.add_subparsers(dest='cmd',required=True)
    for cmd,keys in [('gate',('work','previous')),('raw',('confirm',)),('compare',('work','previous','physical','ppin','pin','qpin'))]:
        parser=sp.add_parser(cmd)
        for k in keys:parser.add_argument(k,type=str if k.endswith('pin') else Path)
    a=vars(ap.parse_args());cmd=a.pop('cmd')
    if cmd=='gate':
        prior=ledger(a['previous']/'scores.sha256',PRIOR_SCORES);rows={}
        for k in ('wiki','play'):
            pin=sha256_file(a['work']/f'{k}-0-targets/result.json')
            _,scope=job(**a,key=k,j=0,prior_pins=prior,newpin=pin);rows[k]=[scope,pin]
        require(rows['wiki'][0]!=rows['play'][0]);result=rows
    elif cmd=='raw':result=raw_q4(**a)
    else:result=compare(**a)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
