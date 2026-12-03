"""Diagnostic only: establish a data dependency on the actual down-loan target before release."""
from contextlib import ExitStack
import json
from time import monotonic_ns as clock
from unittest.mock import patch
import run_down_loan as runner
import thin_packed_graph as graph
from terminal_chain import check_edges
from observe_terminal_chain import observe


def main():
    borrow=runner.DownLoan.borrow;upload=graph.HostProjections._upload;fence=runner.fence_upload
    slot=[];samples=[]
    def acquire(loan,key):
        assert not slot
        v=borrow(loan,key);slot.extend([key,v]);return v
    def send(bank,name):
        v=upload(bank,name)
        if slot:
            assert len(slot)==2 and name==slot[0][2];slot.append(v)
        return v
    def proof(event):
        fence(event);normal=clock()
        key,v,device=slot
        assert device.is_cuda and device.is_contiguous() and device.ndim==1 and device.element_size()==1
        first=device[:32].cpu().numpy().tobytes();last=device[-32:].cpu().numpy().tobytes()
        check_edges(v,device.nbytes,first,last)
        samples.append([key[0],key[1],key[4],normal,clock()]);slot.clear()
    with ExitStack() as hooks:
        for obj,k,fn in ((runner.DownLoan,'borrow',acquire),(graph.HostProjections,'_upload',send),
                         (runner,'fence_upload',proof)):
            hooks.enter_context(patch.object(obj,k,fn))
        observe()
    assert not slot and len(samples)==216
    with open('readback.json','x') as f:json.dump(samples,f,separators=(',',':'))


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    main()
