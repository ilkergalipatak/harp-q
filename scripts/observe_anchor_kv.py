"""Independent swap-free referee. Only irreversible scalars and digests leave RAM."""
import hashlib
import json
import socket
from pathlib import Path
import numpy as np
from anchor_graph import drift
import live_kv as wire


ARMS=('stock','full','partial','warm')


def connection(arm):
    wire.guard()
    if arm not in ARMS:raise ValueError('unknown arm')
    s=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM)
    try:
        s.settimeout(240);s.connect(wire.addr());wire.peer(s);s.sendall(arm.encode().ljust(8))
        return s
    except BaseException:
        s.close();raise


def run():
    cg=wire.guard();gold={};results={}
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as listener:
        listener.settimeout(300);listener.bind(wire.addr());listener.listen(1)
        Path('observer.ready').touch(exist_ok=False)
        for arm in ARMS:
            found=[];con,_=listener.accept()
            with con:
                con.settimeout(240);wire.peer(con)
                assert wire.receive(con,8)==arm.encode().ljust(8)
                for j in range(9):
                    h=hashlib.sha256();up=True;close=True;sse=np.zeros(3);peak=0.
                    for i in range(64):
                        raw=wire.receive(con,8*(16+j)*128*4);h.update(raw)
                        if arm=='stock':gold[j,i]=raw
                        ref=gold[j,i];same,ok,_=wire.compare(ref,raw)
                        if i%32<=16:up &= same
                        close &= ok
                        all_,cold,new,m=drift(ref,raw,16+j)
                        sse+=[all_,cold,new];peak=max(peak,m)
                    found.append(dict(hash=h.hexdigest(),upstream=up,close=close,max_abs=peak,sse=sse.tolist()))
                    con.sendall(b'K')
                assert not con.recv(1)
            results[arm]=found
    assert sum(map(len,gold.values()))==47185920
    with open('kv.json','x') as f:
        json.dump(dict(arms=results,scope=cg.name,swap=0,peak=int((cg/'memory.peak').read_text())),f,sort_keys=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run()
