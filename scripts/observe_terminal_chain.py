"""Observe the retained full model; no replacement of checks, reads, transfers or kernels."""
from contextlib import ExitStack
import json
import os
from time import monotonic_ns as clock
from unittest.mock import patch
import observe_exchange_addresses as observer
import run_packed_thin as packed
from run_down_loan import run
from terminal_chain import TAIL


def observe():
    original=packed.history
    with open('terminal.jsonl','x') as sink:
        def history(e,b,net,state,order,ids,old,**kw):
            if old['warm']:return original(e,b,net,state,order,ids,old,**kw)
            bank=e.bank;read=bank.read;take=bank.take;disk=os.preadv;switch=e.switch
            env=e.fill.__globals__;kernel=env['expand'];alloc=bank.checked.__globals__
            assert 'bytearray' not in alloc
            group=0;record=None;returned=None;log=[];switches=[]

            def paired(k,row):
                nonlocal record
                assert row==8*(group%448)
                if k==0:
                    assert record is None
                    state=('absent' if (row//112)%2 else 'stream' if bank.cache is None else
                           'hit' if row in bank.ready else 'fill')
                    record=dict(row=row,state=state)
                else:assert k==1 and record['row']==row
                return read(k,row)

            def direct(fd,bufs,off):
                if fd!=bank.fd[1]:return disk(fd,bufs,off)
                assert record['state'] in ('stream','fill') and 'disk' not in record
                assert len(bufs)==1 and bufs[0] is bank.buf[2] and off==record['row']*122880
                s=clock();n=disk(fd,bufs,off);stop=clock()
                assert n==TAIL
                record['disk']=[s,stop,off,n];return n

            def materialize(buf):
                if buf is not bank.buf[2]:return bytearray(buf)
                assert 'disk' in record and 'host_copy' not in record
                s=clock();v=bytearray(buf);stop=clock();assert len(v)==TAIL
                record['host_copy']=[s,stop];return v

            def streamed(row):
                nonlocal returned
                assert record['row']==row and record['state']=='stream' and returned is None
                v=take(row);returned=v.data_ptr();return v

            class Launch:
                def __getitem__(self,grid):
                    actual=kernel[grid]
                    def invoke(x,m,y,rank,dst,mode,term,*rest,**kwargs):
                        nonlocal group,record,returned
                        row=record['row'];kind=record['state']
                        assert row==8*(group%448) and bool(term)==(kind!='absent')
                        if kind=='absent':assert y.data_ptr()==x.data_ptr()
                        elif kind=='stream':assert y.data_ptr()==returned and y.nbytes==TAIL
                        else:
                            layer,j=divmod(row,112)
                            assert row in bank.ready and y.nbytes==TAIL
                            assert y.data_ptr()==bank.cache.data_ptr()+(112*(layer//2)+j)*122880
                        s=clock();v=actual(x,m,y,rank,dst,mode,term,*rest,**kwargs)
                        record['launch']=[s,clock()];log.append(record)
                        group+=1;record=returned=None
                        return v
                    return invoke

            def transition(high):
                step,rem=divmod(group,448);assert not rem
                before=e.held();s=clock();v=switch(high);stop=clock()
                switches.append([step,before,e.held(),s,stop]);return v

            with ExitStack() as hooks:
                for obj,key,val in ((bank,'read',paired),(bank,'take',streamed),
                                    (e,'switch',transition),(os,'preadv',direct)):
                    hooks.enter_context(patch.object(obj,key,val))
                hooks.enter_context(patch.dict(env,expand=Launch()))
                hooks.enter_context(patch.dict(alloc,bytearray=materialize))
                result=original(e,b,net,state,order,ids,old,**kw)
            assert group==9*448 and record is returned is None
            print(json.dumps([old['row'],switches,log],separators=(',',':')),file=sink)
            return result
        with patch.object(packed,'history',history),patch.object(observer,'run',lambda b,_:run(b,'early',True)):
            observer.observe(0)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('profile requires assertions')
    assert os.environ['HARP_EXCHANGE_GUARDED']=='1'
    observe()
