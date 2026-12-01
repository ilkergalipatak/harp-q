"""Verify crossed NLLs and independently count unordered versus ordered natural routes."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,MANIFEST,MAP,verify_admission
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_cross import decompose,route_counts
from harpq.physical_cohort import prompt_pins

NATURAL={'control':'029a8486fcb26fa7aa2e69b6acaf2de5683bff21bb4c0921491c2fe7282c20cc',
         'cells':'f52111a8b53982b89d23a83c1feb0397220d85c10d94ebb8578463be851e6ee6'}


def report(parent,pin):
    root=parent/'cross-v1';pins=ledger(root/'scores.sha256',pin)
    tags=('control-control','cells-control','control-cells','cells-cells')
    require(set(pins)=={'source.tgz'}|{t+'/result.json' for t in tags}
            and pins['source.tgz']=='45a264b7193fdd2aa8c8b98383f1f4c644449eb77595f1df832c866b7e806025')
    ref={m:read(parent/m/'result.json',h) for m,h in NATURAL.items()}
    admitted=read(parent/'verified.json','9feba4b065664ad5dde29a2c02bdefadaf76967d6a72b65e34dfb92f2f644bb3')
    windows={};scopes=set()
    for tag in tags:
        mode,source=tag.split('-');v=read(root/tag/'result.json',pins[tag+'/result.json']);verify_admission(GPU,v['idle'])
        require((v['mode'],v['route_source'],v['natural'])==(mode,source,NATURAL[source]) and
                (v['map'],v['original'],v['panel'],v['gpu'],v['boot'],v['pack'])==(
                    MAP,MANIFEST,prompt_pins('dev')[0],GPU,admitted['boot'],admitted['pack'])
                and v['batches']==[ref[source]['batches'][1]] and set(v['windows'])=={'micro'}
                and 0<v['peak']<=4<<30 and v['scope'].startswith('run-'))
        scope_events=dict(line.split() for line in v['events'].splitlines())
        require(scope_events['oom']==scope_events['oom_kill']=='0');scopes.add(v['scope'])
        windows[tag]=v['windows']['micro']
        if mode==source:require(windows[tag]==ref[source]['windows']['micro'])
    require(len(scopes)==4)
    layers=[]
    for i in range(32):
        data=[]
        for mode,v in ref.items():
            raw=bound_bytes(root/(mode+'-'+mode)/'tapes'/f'layer-{i}.bin',
                            v['batches'][1]['selections'][str(i)]['hash'],64*64*59*2)
            data.append(np.frombuffer(raw,'<u2').reshape(64,64,59))
        layers.append(route_counts(*data))
    totals={k:sum(v[k] for v in layers) for k in layers[0]}
    require(totals['sites']==32*64*64 and totals['sites']==sum(totals[k] for k in ('unchanged','order_only','set_changed')))
    out=decompose(*(windows[k] for k in tags))
    require(abs(out['total']['mean']-admitted['dynamic']['delta_nll'])<1e-12)
    return dict(ledger=pin,natural=NATURAL,layers=layers,sites=totals,effects=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('parent',type=Path);p.add_argument('ledger')
    a=p.parse_args();print(json.dumps(report(a.parent,a.ledger),sort_keys=True,allow_nan=False))
