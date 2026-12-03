"""Read actual O_DIRECT extents into aligned staging, carrying only four cold purchases."""
from contextlib import ExitStack
import fcntl
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import sys

import numpy as np
from anchor_warm import admissions
from price_packet_anchor import decode
from score_packet_quality import H,read,vectors

CAP=30<<20
RAM=848<<10
CAT='266d0afa425c59debc01dd3840ea3927b0cf64c217383b9909aafb0fb739da79'
PLAN='ac1e28cd2550c2cc656e1da7e7e50afca970fbbae1b02d8d79170c9860b208c6'
PANEL='0f7f8bf0828323988ab4cf22a3bbf7ded35783c04004aecae7429474fffdee78'


def prep():
    cat=Path('anchor/catalog.json').read_bytes()
    assert sha256(cat).hexdigest()==CAT and len(cat)==11029
    with open('catalog.4k','xb') as f:f.write(cat+bytes(12288-len(cat)))


def run():
    assert H(Path('children.json'))==PLAN
    plan=read(Path('children.json'));mask=sum(plan['pairs'],[])
    panel=Path(os.environ['PANEL']);assert H(panel/'report.json')==PANEL
    records=[]
    with ExitStack() as st:
        buf=st.enter_context(mmap.mmap(-1,512*1024))
        def source(path):
            fd=os.open(path,os.O_RDONLY|os.O_DIRECT);st.callback(os.close,fd)
            assert fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT
            return fd
        fd=[source('catalog.4k'),source('anchor/base.pack'),source('anchor/low.pack')]
        for prior in read(panel/'report.json')['records']:
            row=prior['row'];d=panel/f'row.{row}';assert H(d/'panel.json')==prior['panel']
            steps=read(d/'panel.json')['steps']
            x=vectors(d,steps,'x',14336);old=vectors(d,steps,'y',4096)
            cache={};steps_out=[]
            for j,(start,end) in enumerate([(0,8),(8,16),*((v,v+1) for v in range(16,24))]):
                paid=reads=hits=hit_bytes=0
                def take(file,off,n):
                    nonlocal paid,reads
                    assert off%4096==n%4096==0 and 0<n<=len(buf) and paid+n<=CAP
                    with memoryview(buf)[:n] as view:
                        got=os.preadv(file,[view],off)
                        if got!=n:raise IOError('short aligned direct read')
                        paid+=got;reads+=1
                        return bytes(view)
                catalog=take(fd[0],0,12288)
                assert sha256(catalog[:11029]).hexdigest()==CAT and not any(catalog[11029:])
                entries=json.loads(catalog[:11029])['rows']
                sizes=[v[1][1] for v in entries]
                full=12288+sum(p[1] for pair in entries for p in pair)
                keep=admissions(plan['pairs'],sizes,RAM,full,CAP)
                assert len(keep)==4 and sum(sizes[k] for k in keep)==RAM
                assert set(cache)==(set(keep) if j else set())
                vec=x[start:end].astype(np.float64);pieces=[]
                for i in range(32):
                    sides=[]
                    for k in (2*i,2*i+1):
                        raw=[]
                        for s in range(2 if j or mask[k] else 1):
                            off,n,h=entries[k][s]
                            if s and k in cache:
                                assert j and len(cache[k])==n
                                val=cache[k];hits+=1;hit_bytes+=n
                            else:
                                val=take(fd[s+1],off,n)
                                if s and k in keep:
                                    assert not j and mask[k] and k not in cache
                                    cache[k]=val
                            assert sha256(val).hexdigest()==h
                            raw.append(val)
                        w=decode(raw[0],raw[1] if len(raw)==2 else None,k).reshape(128,-1)
                        inp=vec[:,7680:] if k%2 else vec[:,:7680]
                        sides.append(inp@w.astype(np.float64).T)
                    pieces.append((sides[0]+sides[1]).astype('<f4'))
                out=np.concatenate(pieces,axis=1)
                assert sum(map(len,cache.values()))==RAM and set(cache)==set(keep)
                assert (paid,reads,hits,hit_bytes)==(31350784,125,4 if j else 0,RAM if j else 0)
                delta=float(np.max(np.abs(out-old[start:end])))
                if j:assert np.allclose(out,old[start:end],atol=2e-4,rtol=2e-4)
                steps_out.append(dict(paid=paid,reads=reads,hits=hits,hit_bytes=hit_bytes,max_q4_abs=delta,
                                      hash=sha256(out.tobytes()).hexdigest()))
            records.append(dict(row=row,keep=keep,steps=steps_out))
    return dict(panel=PANEL,plan=PLAN,charge_ram=RAM,aligned_staging=512<<10,cap=CAP,records=records)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    if sys.argv[1]=='prepare':prep()
    elif sys.argv[1]=='verify':print(json.dumps(run(),sort_keys=True,allow_nan=False))
    else:raise ValueError('unknown action')
