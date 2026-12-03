"""Use only the two qualified middle witnesses and the original common index (no weights)."""
import json
import os
from pathlib import Path
import statistics
from harpq.integrity import sha256_file as H
from harpq.mistral_gguf_control import layout
from thin_common import extents
from down_window import identify


def screen(root):
    w=root/'witness.json';wp=json.loads(w.read_bytes())
    index=Path(os.environ['TWIN'])/'common.json'
    assert H(index)=='f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303'
    meta=json.loads(index.read_bytes());names=layout();bywire=extents(meta['rows'],meta['size'])
    down=[bywire[names[f'model.layers.{i}.mlp.down_proj'][0]] for i in range(32)]
    selected=None;out={}
    for mode,arm in wp['arms'].items():
        p=root/('w.'+mode)
        for n in ('addresses.jsonl','temporal.jsonl','middle.jsonl'):assert H(p/n)==arm['pins'][n]
        def load(n):
            with (p/n).open() as f:return [json.loads(s) for s in f]
        add=load('addresses.jsonl');tem=load('temporal.jsonl')[9:];tickets=load('middle.jsonl')[9:]
        assert len(add)==len(tem)==len(tickets)==18
        spans=[];misses=[]
        for i,(a,ev,t) in enumerate(zip(add,tem,tickets,strict=True)):
            bylayer=identify(a[4],down,14,3735552)
            if i%9==0:
                assert len(bylayer)==32;continue
            if selected is None:selected=bylayer
            assert selected==bylayer and a[:2]==[40+i//9,i%9]
            # Conservative descriptive span: completion of first group read
            # to ownership of the final middle, strictly before down demand.
            r={row:e for tag,row,k,s,e in ev if tag=='read'};assert len(r)==len(t)==448
            gaps=[t[14*(l+1)-1][-1]-r[8*14*l] for l in bylayer]
            assert min(gaps)>0
            spans.append(sum(gaps)/1e6)
            misses.append(sum(n for tag,off,n in a[4] if tag=='common'))
        assert len(spans)==16 and len(set(misses))==1
        out[mode]=dict(common_bytes=misses[0],mean_in_layer_span_ms=statistics.mean(spans))
    return dict(witness=H(w),index=H(index),by_layer=selected,bytes=sum(selected.values()),arms=out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence requires assertions')
    print(json.dumps(screen(Path.cwd()),sort_keys=True))
