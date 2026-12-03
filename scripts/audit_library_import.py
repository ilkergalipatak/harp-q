"""Recompute per-file physical page-set differences from the saved bitmaps."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import zlib

from library_residency import changes


def audit(root):
    assert (root/'terminal.status').read_text()=='0\n'
    catalog=None;scopes=set();out=[]
    for arm in ('first','second'):
        path=root/arm
        def load(k):return json.loads((path/k).read_bytes())
        x=load('bitmaps.json');s=load('scope.json');a,b=s['before'],s['after']
        assert s['status']==0 and a['scope']==b['scope']==x['scope'] not in scopes
        scopes.add(x['scope'])
        assert a['limits']==b['limits']==[1472<<20,1536<<20,0] and 0<b['peak']<=1536<<20
        assert all(b['events'][k]==0 for k in ('max','oom','oom_kill'))
        if catalog is None:catalog=x['catalog']
        assert catalog==x['catalog'] and len(catalog)==31
        rows=x['rows'];assert [r['label'] for r in rows]==['entry','torch','triton','transformers','imports']
        steps=[];before=None;entry=None
        for r in rows:
            assert r['after']>=r['before'] and set(r['maps'])==set(catalog)
            current={k:zlib.decompress(base64.b64decode(v,validate=True)) for k,v in r['maps'].items()}
            if entry is None:entry=current
            prev=before if before is not None else current
            parts={k:changes(prev[k],v,catalog[k][2]) for k,v in current.items()}
            steps.append(dict(label=r['label'],guest_end=r['after'],probe_io=r['after']-r['before'],
                              file=r['file'],shmem=r['shmem'],current=r['current'],
                              gained=sum(v['gained'] for v in parts.values()),lost=sum(v['lost'] for v in parts.values())))
            before=current
        net={k:changes(entry[k],v,catalog[k][2]) for k,v in current.items()}
        model_io=rows[-1]['before']-rows[0]['after']-sum(z['probe_io'] for z in steps[1:-1])
        assert model_io>=0
        out.append(dict(scope=x['scope'],high=b['events']['high'],phases=steps,files=net,import_guest=model_io,
                        endpoint_gained=sum(v['gained'] for v in net.values()),endpoint_lost=sum(v['lost'] for v in net.values()),
                        pins={k:sha256((path/k).read_bytes()).hexdigest() for k in ('scope.json','bitmaps.json')}))
    return dict(catalog_bytes=sum(v[2] for v in catalog.values()),runs=out)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    print(json.dumps(audit(Path.cwd()),sort_keys=True))
