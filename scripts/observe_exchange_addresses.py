"""Separate, untimed evidence pair: physical preadv identities + CUPTI H2D activities."""
import ctypes
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns, sleep
from unittest.mock import patch
from harpq.integrity import sha256_file as H
import run_packed_thin as packed
from run_ram_exchange import run


def observe(swap,*,warm_cupti=False):
    libpath=Path(os.environ["SP"])/"trace.so"
    assert H(libpath)=="701611f99c29d373b55ad1a3981bebe943dc69548718583f1506a4524db805a0"
    lib=ctypes.CDLL(str(libpath));started=False;history=packed.history
    with open("addresses.jsonl","x") as output:
        def traced(e,b,net,state,order,ids,old,**kw):
            nonlocal started
            if not started and (warm_cupti or not old["warm"]):
                assert lib.stream_start(b"gpu.tsv")==0;started=True
            if old["warm"]:return history(e,b,net,state,order,ids,old,**kw)
            names=dict(zip((b.b.fd,*e.bank.fd),("common","coupled","tail"),strict=True))
            assert len(names)==3
            events=None;preadv=os.preadv
            guarded=os.environ.get("HARP_EXCHANGE_GUARDED")=="1"
            class Recorder:
                def begin(self,j):
                    nonlocal events
                    assert events is None;events=[]
                    if guarded:
                        self.outer=monotonic_ns();sleep(.010)
                        self.open=monotonic_ns();sleep(.010)
                def finish(self,j,start,stop):
                    nonlocal events
                    item=[old["row"],j,start,stop,events]
                    if guarded:
                        sleep(.010);close=monotonic_ns();sleep(.010)
                        item.append([self.outer,self.open,start,stop,close,monotonic_ns()])
                    print(json.dumps(item,separators=(",",":")),file=output)
                    events=None
            def read(fd,bufs,off):
                n=preadv(fd,bufs,off)
                if events is not None:events.append((names[fd],off,n))
                return n
            with patch.object(os,"preadv",read):
                return history(e,b,net,state,order,ids,old,probe=Recorder(),**kw)
        with patch.object(packed,"history",traced):run(0,swap)
        assert started and lib.stream_stop()==0


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    assert sys.argv[1] in ("0","1");observe(int(sys.argv[1]))
