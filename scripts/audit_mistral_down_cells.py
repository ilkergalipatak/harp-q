"""Portable replay of the equal-byte down-only development gate, not the up experiment."""
import argparse
import json
from pathlib import Path
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,MANIFEST,MAP,verify_admission
from harpq.anchor_packets import frame_size
from harpq.mistral_cell_pack import projection_scope,down_levels
from harpq.mistral_cell_receipts import compare
from harpq.mistral_spec import SHARDS
from harpq.physical_cohort import prompt_pins


def report(d,baseline,pin):
    ids=ledger(d/'scores.sha256',pin);full,_,prior=prompt_pins('dev')
    require(set(ids)=={'builder.tgz','source.tgz','pack/manifest.json','control/result.json','cells/result.json'})
    pack=read(d/'pack/manifest.json',ids['pack/manifest.json']);ns,shape=projection_scope('down')
    require((pack['format'],pack['original'],pack['shards'])==('MC1',MANIFEST,{k:list(v) for k,v in SHARDS.items()})
            and set(pack['matrices'])==ns)
    sizes=[shape[0]//128*frame_size(shape[1],i) for i in range(4)]
    require(all(v['shape']==shape and v['size']==sizes for v in pack['matrices'].values()))
    old=read(baseline,prior);records=[]
    for mode in ('control','cells'):
        v=read(d/mode/'result.json',ids[mode+'/result.json']);verify_admission(GPU,v['idle'])
        require((v['role'],v['mode'],v['gpu'],v['map'],v['original'],v['panel'],v['pack'])==
                ('down',mode,GPU,MAP,MANIFEST,full,ids['pack/manifest.json'])
                and v['scope'].startswith('run-') and 0<v['peak']<=4<<30 and set(v['down_depths'])=={'micro','staticmicro'})
        for levels in v['down_depths'].values():
            require(len(levels)==32 and down_levels({f'model.layers.{i}.mlp.down_proj':n for i,n in enumerate(levels)})==levels)
        ev=dict(line.split() for line in v['events'].splitlines());require(ev['oom']==ev['oom_kill']=='0')
        records.append(v)
    c,n=records;require(c['boot']==n['boot'] and c['scope']!=n['scope'])
    return dict(pack=ids['pack/manifest.json'],scores=pin,baseline=prior,boot=c['boot'],bytes_per_stage=sizes,
                down_depths=c['down_depths']['micro'],peaks=[c['peak'],n['peak']],**compare(old,c,n))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('baseline',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(report(a.study,a.baseline,a.pin),sort_keys=True,allow_nan=False))
