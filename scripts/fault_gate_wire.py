"""Negative receipts on in-memory copies of real sampled frames; never modify originals."""
import json
from pathlib import Path
from gate_wire import HDR,ZERO,h,open_frame


def run():
    src=Path('sample.json').read_bytes()
    assert h(src).hex()=='2cc4dca37d66e1c7f3b7f8b6c89c99f21e9a1c3dfa59cf96cc03b225ed76a147'
    row,other=[r for r in json.loads(src)['records'] if r['lengths'][2]][:2]
    k=row['k']
    def get(r,s):
        d=Path(f"sample-data/{r['k']}.{s}.frame").read_bytes()
        assert h(d).hex()==r['wire'][s];return d
    p,m,t,flat=(get(row,s) for s in range(4))
    for s,d,dep in [(0,p,ZERO),(1,m,h(p)),(2,t,h(m)),(3,flat,ZERO)]:open_frame(k,s,d,dep)
    def flip(d,i):
        b=bytearray(d);b[i]^=1;return bytes(b)
    size=HDR.unpack_from(p)[4]
    assert len(p)>HDR.size+size
    cases=[('body',0,flip(p,HDR.size+5),ZERO),('padding',0,flip(p,-1),ZERO),
           ('truncation',0,p[:-4096],ZERO),('wrong_group',0,get(other,0),ZERO),
           ('middle_no_parent',1,m,ZERO),('middle_wrong_parent',1,m,h(get(other,0))),
           ('terminal_no_middle',2,t,h(p)),('flat_as_prefix',0,flat,ZERO)]
    for name,s,b,dep in cases:
        try:open_frame(k,s,b,dep)
        except ValueError:pass
        else:raise AssertionError(name)
    return dict(group=k,unchanged=row['wire'],rejected=[c[0] for c in cases])


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(run(),sort_keys=True))
