"""Replay every old physical receipt; compare like histories for each paired policy."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import GPU,read,require
from audit_marian_clock import ARMS,DOCS,ledger,unique_periods
from audit_marian_policy_clock import period
from harpq.integrity import sha256_file
from harpq.marian_cache_clock import policy_cost
from harpq.marian_unpack import admission,decision,periods
from harpq.mixtral_wsl import verify_admission


def verified_period(wmt,d,arm,cell,i,pin,library):
    scope,clocks,meta=period(wmt,d/cell,arm,i,pin)
    m=read(d/f'{cell}/{arm}/p{i}/manifest.json',pin)
    require(not {'phase_period','fenced','split_fetch'}&m.keys(),'internal probes in clock')
    if cell=='fused':
        steps=meta['steps']+sum(len(r['ids']) for r in m['warmups'])
        require(m['unpack_sha']==library and m['unpack_calls']==6*steps,'skipped or wrong GPU operator')
        meta.update(unpack_calls=m['unpack_calls'])
    else:require(not {'unpack_sha','unpack_calls'}&m.keys(),'unexpected fused control')
    meta['policy']=cell
    return scope,clocks,meta


def audit(wmt,d,pin):
    require(sha256_file(d/'receipts.sha256')==pin,'wrong ledger')
    pins=ledger(d/'receipts.sha256')
    keys={'operator.json'};lib=admission(read(d/'operator.json',pins['operator.json']))
    docs=read(wmt/'free-v1/score-v1/witness.json',DOCS)['docs']
    require(len(docs)==256 and len(set(docs))==170,'wrong WMT panel')
    meta={};counts={};scopes=[];e=[];u=[];primary=[];effects={}
    for arm in ARMS:
        grouped={k:[] for k in ('eager','fused','folded')}
        for j,(cell,i) in enumerate(periods()):
            idle=f'idle-{arm}-{j}.json';tag=f'{cell}/{arm}/p{i}';name=tag+'/manifest.json'
            keys.update([idle,name]);verify_admission(GPU,read(d/idle,pins[idle]))
            s,c,m=verified_period(wmt,d,arm,cell,i,pins[name],lib);scopes.append(s)
            meta[tag]=m;grouped[cell].append(c)
            if cell=='eager':e.append(m['torch_peak'])
            if cell=='fused':u.append(m['torch_peak'])
        counts[arm]=[meta[f'eager/{arm}/p0']['steps'],meta[f'folded/{arm}/p1']['steps']]
        for ctl in ('eager','folded'):
            v=policy_cost(grouped[ctl],grouped['fused'],docs,teacher=arm=='teacher-stream')
            if ctl=='eager':primary.append(v.copy())
            v['candidate']=v.pop('wide');v['control']=v.pop('folded')
            effects[f'{arm}/fused-vs-{ctl}']=v
    require(set(pins)==keys,'unexpected ledger entries')
    return dict(ledger=pin,operator=lib,scopes=unique_periods(scopes),steps_dynamic_static=counts,
                periods=meta,effects=effects,keep_dynamic=decision(primary,e,u),external_claim=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('wmt',type=Path);p.add_argument('out',type=Path)
    p.add_argument('pin');a=p.parse_args();print(json.dumps(audit(a.wmt,a.out,a.pin),sort_keys=True,allow_nan=False))
