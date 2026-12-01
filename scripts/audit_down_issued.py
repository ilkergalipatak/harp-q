"""Descriptive time-aligned comparison, separate from the frozen full-history verdict."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_micro_teacher import archive, ledger, read, require, verify_scope
from audit_micro_wire import GPU, compare_outputs, verify_admission
from harpq.anchor_wire import score_events

PRIMARY='2a3da8b48fceda6650d750ac4fde7a6746353ec7f65cd787732722ccc3ee6a4c'


def compare(x,c,y,p):
    return dict(**compare_outputs(x,c,(y,p)),rank_sites=np.argwhere(np.any(c!=p,axis=2)).tolist())


def audit(root,pin):
    parent=root.parent;old=read(parent/'verified.json',PRIMARY)
    require(old['passed'] is False and old['physical_exact']=={'wiki':True,'play':True})
    prior=ledger(parent/'receipts.sha256',old['ledger']);fresh=ledger(root/'receipts.sha256',pin)
    tags=['g4-oracle-wiki','g4-oracle-play'];keys=('scope-start','scope-end','result','stream')
    require(set(fresh)=={f'{t}/{k}.json' for t in tags for k in keys})
    out={};seen=set();prev=0
    for tag in tags:
        source=tag.split('-')[-1]
        def record(study,pins,tag,key):
            name=f'{tag}/{key}.json'
            return read(study/name,pins[name])
        a,b,r,w=[record(root,fresh,tag,k) for k in keys]
        require(verify_scope(a,b,4,prev,seen)=='finished' and b['peak']<=4<<30)
        prev=b['end'];seen.add(b['scope']);verify_admission(GPU,r['idle'])
        orig=record(parent,prior,tag,'result');wire=record(parent,prior,tag,'stream')
        require(r['gpu']==GPU and all(r[k]==orig[k] for k in ('gpu','manifest','map','probe','mc1','inputs','emitted'))
                and w['rc']==0 and w['request']==wire['request']
                and a['begin']<=w['launch']<w['events'][-1][1]<=b['end'])
        ev=score_events(w['launch'],w['events'],w['request'],'own')
        require(ev==w['scores'] and ev['tokens']==r['emitted']==old['periods'][tag]['tokens']
                and ev['stop']==wire['scores']['stop']=='horizon' and len(ev['tokens'])==4)
        x,c=archive(root/tag/'issued.npz',r['issued'],19)
        y,p=archive(root/tag/'own.npz',r['archive'],19)
        yo,po=archive(parent/tag/'own.npz',orig['archive'],19)
        require(np.array_equal(y.view('u4'),yo.view('u4')) and np.array_equal(p,po)
                and x[15:].argmax(1).tolist()==r['emitted']
                and np.array_equal(x[-1].view('u4'),y[-1].view('u4')) and np.array_equal(c[-1],p[-1]))
        cells={}
        for g in (2,4):
            t=f'g{g}-physical-{source}';phys=record(parent,prior,t,'result')['panels']['own']['archive']
            z,v=archive(parent/t/'own.npz',phys,19)
            require(z[15:].argmax(1).tolist()==r['emitted'] and
                    compare_outputs(z,v,(y,p))==old['periods'][t]['strict_common'])
            cells[g]=compare(z,v,x,c)
        require(cells[2]==cells[4])
        out[source]=dict(issued_vs_final=compare(x,c,y,p),physical_vs_issued=cells[2],
                         tokens=r['emitted'],issued=r['issued'],scope=b['scope'])
    return dict(primary=PRIMARY,primary_passed=False,receipts=pin,sources=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('pin')
    a=p.parse_args();print(json.dumps(audit(a.study,a.pin),sort_keys=True,allow_nan=False))
