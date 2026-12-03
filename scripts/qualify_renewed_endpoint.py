"""New scratch variant, same fixed endpoint and resource tests; never an original-panel clock."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import qualify_cold_endpoint as prior
from scratch_handoff import renew


def run(block,mode):
    import run_packed_thin as packed
    import thin_packed_graph as graph
    from thin_common_bank import StreamCommon
    init=graph.HostProjections.__init__;history=packed.history
    receipt={};ptr=None;rows=[]
    def handoff(obj,bank,e,names):
        nonlocal ptr
        init(obj,bank,e,names)
        assert type(bank) is StreamCommon and not receipt and not obj.cache.values and not obj.ram.values
        assert not e.held() and (bank.calls,bank.paid)==(67,182312960)
        live=max(bank.extents[bank.spec[n][0]][1] for n in obj.all)
        old=bank.buf;size=len(old);assert (size,live)==(107520000,48168960)
        graph.t.cuda.synchronize()
        bank.buf=ptr=renew(old,live,os.sysconf('SC_PAGE_SIZE'))
        assert old.closed and len(ptr)==size and (bank.calls,bank.paid)==(67,182312960)
        receipt.update(capacity=size,retired=True,largest_live=live)
    def watched(e,b,net,st,order,ids,old,**kw):
        assert ptr is not None and b.b.buf is ptr
        result=history(e,b,net,st,order,ids,old,**kw)
        assert b.b.buf is ptr and len(result['steps'])==9
        rows.append(old['row']);return result
    with patch.object(graph.HostProjections,'__init__',handoff),patch.object(packed,'history',watched):
        prior.run(block,mode)
    assert rows==[4,*prior.pair(prior.registration()['inputs'],0,block)]
    with open('handoff.json','x') as f:json.dump(dict(**receipt,rows=rows,mode=mode),f,sort_keys=True)


def check(block,mode):
    r=prior.check(block,mode);p=prior.ROOT/f'{block}.{mode}'/'handoff.json'
    assert prior.load(p)==dict(capacity=107520000,retired=True,largest_live=48168960,rows=list(r['rows']),mode=mode)
    r['handoff']=prior.H(p);return r


def join(block):
    v=prior.join(block)
    v['handoff']={m:check(block,m)['handoff'] for m in prior.MODES}
    q=Path(os.environ['QO'])/'scratch-result.json'
    assert prior.H(q)=='654009427a4eb1ab6598c5b0eb5604ad7247dd8628e9e8dbc637afeef5685283' and prior.load(q)['pass_resource']
    v['resource_parent']=prior.H(q)
    if block==0:
        partial=Path(os.environ['QP'])/'0.base/scores.f32'
        assert prior.H(partial)=='6dc6425639f386e4125b05efcae4d79d62a47310f72189db910024384d53e7c1'
        revoked=partial.read_bytes();assert len(revoked)==12*128000
        with (prior.ROOT/'0.base/scores.f32').open('rb') as f:assert f.read(len(revoked))==revoked
        v['unchanged_partial_prefix']=prior.H(partial)
    return v


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    op,b,*args=sys.argv[1:];b=int(b)
    if op=='run' and len(args)==1:run(b,args[0])
    elif op=='check' and len(args)==1:check(b,args[0])
    elif op=='join' and not args:print(json.dumps(join(b),sort_keys=True))
    else:raise ValueError('expected run, check or join')
