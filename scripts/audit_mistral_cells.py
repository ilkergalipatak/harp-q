"""Offline Mac/WSL replay of both development workers, with frozen pack and baseline."""
import argparse
import json
from pathlib import Path
from audit_micro_teacher import ledger,read,require
from audit_micro_wire import GPU,MANIFEST,MAP,verify_admission
from harpq.mistral_cell_receipts import compare
from harpq.physical_cohort import prompt_pins


def report(d,original,pin):
    files=ledger(d/'scores.sha256',pin)
    require(set(files)=={'builder.tgz','source.tgz','pack/manifest.json','control/result.json','cells/result.json'})
    require(files['pack/manifest.json']=='8f26572dcbc19ce460b1bb396b942a9298ef8402ca619f87109ab9e821dc4fa3'
            and files['builder.tgz']=='30621f3f0a6f9be8563b90d0b0777791d3e7974f939f1c777dc287e6208927dd'
            and files['source.tgz']=='d64dc11361f4313f2692d0b1ce4c8accf9d437d240a2b05640d11970b28686fb')
    pack=read(d/'pack/manifest.json',files['pack/manifest.json'])
    require(pack['format']=='MC1' and pack['original']==MANIFEST and len(pack['matrices'])==32)
    full,_,prior=prompt_pins('dev');old=read(original,prior);records=[]
    for mode in ('control','cells'):
        v=read(d/mode/'result.json',files[mode+'/result.json']);verify_admission(GPU,v['idle'])
        require((v['mode'],v['gpu'],v['original'],v['map'],v['panel'])==(mode,GPU,MANIFEST,MAP,full)
                and v['pack']==files['pack/manifest.json'] and 0<v['peak']<=4<<30 and v['scope'].startswith('run-'))
        ev=dict(line.split() for line in v['events'].splitlines());require(ev['oom']==ev['oom_kill']=='0')
        records.append(v)
    c,n=records;require(c['scope']!=n['scope'] and c['boot']==n['boot'])
    return dict(ledger=pin,baseline=prior,pack=files['pack/manifest.json'],boot=c['boot'],
                peaks=[c['peak'],n['peak']],**compare(old,c,n))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('original',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(report(a.study,a.original,a.pin),sort_keys=True,allow_nan=False))
