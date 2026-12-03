"""Observe the incumbent's original authenticated copies on the real default-allocator graph."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import monotonic_ns
from unittest.mock import patch
from audit_down_loan import cell,H,load
from parent_copy_spans import charge
import run_packed_thin as packed
from run_rolling_ticket import run


def worker():
    original=packed.history
    with open('copies.jsonl','x') as sink:
        def history(e,b,net,state,order,ids,old,**kwargs):
            if old['warm']:return original(e,b,net,state,order,ids,old,**kwargs)
            bank=e.bank;checked=bank.checked;table=checked.__globals__;finish=bank.pipe.finish
            assert 'bytearray' not in table
            scratch=tuple(tuple(map(id,pair)) for pair in bank.slots)
            assert len({i for pair in scratch for i in pair})==4
            key=None;events=[];step=0
            def check(k,row):
                nonlocal key
                assert key is None
                key=(k,row)
                try:
                    v=checked(k,row);assert key is None
                    return v
                finally:key=None
            def copy(buf):
                nonlocal key
                k,row=key;assert buf is bank.buf[k]
                slot=2 if k==2 else next(i for i,pair in enumerate(scratch) if id(buf)==pair[k])
                a=monotonic_ns();v=bytearray(buf);end=monotonic_ns()
                events.append((row,k,slot,len(v),a,end));key=None
                return v
            def boundary():
                nonlocal step
                ans=finish();assert key is None
                print(json.dumps([old['row'],step,events],separators=(',',':')),file=sink)
                events.clear();step+=1;return ans
            with ExitStack() as ctx:
                ctx.enter_context(patch.object(bank,'checked',check))
                ctx.enter_context(patch.dict(table,bytearray=copy))
                ctx.enter_context(patch.object(bank.pipe,'finish',boundary))
                result=original(e,b,net,state,order,ids,old,**kwargs)
            assert step==9 and not events;return result
        with patch.object(packed,'history',history):run(0,'base')


def audit(root,wv):
    path=wv/'allocator-graph/result.json'
    assert H(path)=='307c45e1d69ae7b9321899632bc33325279bd3aff3bb8ae503aee504793f57e8'
    reference=load(path);p=root/'profile';q=cell(p,'early',0)
    assert load(p/'wave-mode.json')==dict(mode='base',layers=0,terminal=0,allocator=[None,None],scope=q['scope'])
    records=[json.loads(line) for line in (p/'copies.jsonl').read_text().splitlines()]
    assert [(r,j) for r,j,_ in records]==[(r,j) for r in (40,41) for j in range(9)]
    summary={}
    for i,row in enumerate((40,41)):
        old=median(reference['request_s'][k][i] for k in (0,3))
        elapsed=q['data'][row][0];ms=[];bytes_=[]
        for r,j,events in records:
            if row!=r:continue
            ns,paid=charge(events,4<=j<=6);ms.append([n/1e6 for n in ns]);bytes_.append(paid)
        parent=sum(sum(z[:2]) for z in ms)
        summary[row]=dict(ms=ms,bytes=bytes_,parent_ms=parent,request_s=elapsed,reference_s=old,
                          perturb_pct=100*(elapsed/old-1),copy_fraction_pct=parent/(10*old))
    qualified=all(abs(v['perturb_pct'])<=10 for v in summary.values())
    return dict(rows=summary,qualified=qualified,material=qualified and all(v['copy_fraction_pct']>5 for v in summary.values()),
                scope=q['scope'],host=q['host'],board=q['board'],pins=dict(q['pins'],copies=H(p/'copies.jsonl')))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if sys.argv[1:]==['worker']:worker()
    elif sys.argv[1:]==['audit']:print(json.dumps(audit(Path.cwd(),Path(os.environ['WV'])),sort_keys=True,allow_nan=False))
    else:raise ValueError('worker or audit')
