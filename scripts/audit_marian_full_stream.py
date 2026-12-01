"""Offline ME1 full translation replay, with no model weights or Torch."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import GPU, SEAL, read, require
from audit_marian_wmt_teacher import CAL, PANEL
from harpq.marian_full_stream import ME1, UNPACK, WMT_VIEW, blind_sources, inspect_case, full_decision
from harpq.mixtral_wsl import verify_admission


def audit(core,study,pins,wmt=False):
    mp,rp,sp=pins
    seal=read(core/'seal.json',SEAL);src=[r['src'] for r in read(core/'panel.json',seal['panel'])['test']]
    meta=read(study/'meta.json',mp);me1=read(study/'manifest.json',ME1)
    require((meta['core'],meta['me1'],meta['cal'],meta['unpack'])==(SEAL,ME1,CAL,UNPACK)
            and src==me1['source_ids'] and len(src)==12 and len(bytes.fromhex(meta['vocab']))==32
            and len(bytes.fromhex(meta['thin']))==32,'wrong fixtures')
    if wmt:
        view=read(study/'free.json',WMT_VIEW);require(view['panel']==PANEL,'wrong WMT panel')
        other=blind_sources(view['rows'])
        require(not set(map(tuple,src)).intersection(map(tuple,other)),'overlap with authored sources')
        src=other
    controls=[];arms={}
    for name,pin in [('resident',rp),('stream',sp)]:
        w=read(study/(name+'.json'),pin);verify_admission(GPU,w['idle'])
        require(w.get('view')==(WMT_VIEW if wmt else None) and
                (w['pin'],w['vocab'],w['tied_refs'],w['mode'],w['gpu'],w['cap'],w['swap'])==
                (mp,meta['vocab'],4,name,GPU,4,0) and 0<w['host_peak']<=4<<30
                and w['scope'].startswith('run-') and w['begin']<w['end'],'inadmissible process')
        frames=[0,0];direct=[0,0];guest=[0,0]
        for row,flow,ids in zip(w['rows'],w['flows'],src,strict=True):
            inspect_case(row,flow,ids,name=='stream')
            for j in range(2):
                frames[j]+=sum(x[j+1] for x in flow['encode'])
                direct[j]+=row['file_h2d'][j]
                guest[j]+=flow[('guest_encode','guest_decode')[j]]
        require(w['unpack_calls']==6*sum(len(r['ids']) for r in w['rows']),'wrong decoder call count')
        phases=w['phases']
        require([p[0] for p in phases]==['setup',*(['source','decode']*len(src)),'exit']
                and all(0<cur<=peak<=maxres and cur<=res<=maxres for _,cur,peak,res,maxres in phases)
                and all(a[1]<=b[2] and a[3]<=b[4] for a,b in zip(phases,phases[1:])),'incomplete HWM coverage')
        by_phase={s:max(p[2] for p in phases if p[0]==s) for s in ('setup','source','decode','exit')}
        arms[name]=dict(pin=pin,phase_peak=by_phase,allocated=max(by_phase.values()),
                        reserved=max(p[4] for p in phases),host_peak=w['host_peak'],
                        encoder_file_h2d=frames,decoder_file_h2d=direct,guest_source_decode=guest)
        controls.append(w)
    first,second=controls
    require(all(first[k]==second[k] for k in ('boot','torch','cuda')) and first['end']<=second['begin']
            and first['scope']!=second['scope'],'not separate non-overlapping processes')
    return dict(meta=mp,arms=arms,sentences=len(src),source_tokens=sum(map(len,src)),
                generated=sum(len(r['ids']) for r in first['rows']),decoder_calls=first['unpack_calls'],
                torch=first['torch'],cuda=first['cuda'],**(dict(view=WMT_VIEW,
                capped=sum(r['capped'] for r in first['rows'])) if wmt else {}),**full_decision(first['rows'],second['rows'],
                arms['resident']['allocated'],arms['stream']['allocated']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('core',type=Path);p.add_argument('study',type=Path)
    p.add_argument('pins',nargs=3);p.add_argument('--wmt',action='store_true')
    print(json.dumps(audit(**vars(p.parse_args())),sort_keys=True,allow_nan=False))
