"""Time the admitted CPU reader in isolation; not a GPU or token measurement."""
import json
import os
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch
import numpy as np
from budget_scope import cgroup, read_bytes
from clock_three_bit_decode import Banks, env
from harpq.integrity import sha256_file as H
if not __debug__: raise RuntimeError('use verification-enabled Python')
scope=cgroup(4);reader=Banks()
assert H(env('M'))=='d000aa0ddf616380a1e45544712b58dab3533e3cfb12354354ab7630036f0d62'
mask=np.unpackbits(np.fromfile(env('M'),'u1'),bitorder='little')
real=os.preadv
def timed(*args):
    a=perf_counter_ns();n=real(*args);calls.append(perf_counter_ns()-a);return n
rows=[]
for r in range(-1,4):
    for arm in (('harp','static') if r%2 else ('static','harp')):
        calls=[];start_bytes=reader.total
        with patch.object(os,'preadv',timed):
            guest=read_bytes();start=perf_counter_ns()
            for row in range(0,3584,8):
                if arm=='static':
                    reader.read('static.pack',row,8)
                else:
                    reader.read('base.pack',row,8)
                    for j in np.flatnonzero(mask[row:row+8]):
                        reader.read('res.pack',row+int(j),1)
            elapsed=perf_counter_ns()-start;guest=read_bytes()-guest
        assert len(calls)==(448 if arm=='static' else 2352)
        assert guest==reader.total-start_bytes==(1568 if arm=='static' else 1596)<<20
        rows.append([r,arm,elapsed,sum(calls),len(calls),guest])
out=dict(rows=rows,scope=scope.name,host=int((scope/'memory.peak').read_text()),events=(scope/'memory.events').read_text())
with open('reader.json','x') as f:json.dump(out,f,sort_keys=True)
print({arm:np.median([x[2:4] for x in rows if x[1]==arm and x[0]>=0],axis=0).tolist() for arm in ('static','harp')},H(Path('reader.json')))
