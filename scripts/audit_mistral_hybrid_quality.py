"""Verify the fixed 14-layer comparator on both confirmed Mistral panels, without timing."""
from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from audit_mistral_window_risk import QUALITY_PINS
from audit_qconfirm import audited_windows
from audit_qlayer import check_external,read,require
from harpq.lazy_experts import bound_bytes
from harpq.qconfirm import check_placement,placement_replay


def run(a):
    pairs=[line.split() for line in bound_bytes(a.study/'receipts.sha256',a.pin,4096).decode().splitlines()]
    pins={n:h for h,n in pairs}
    require(len(pins)==len(pairs)==16 and set(pins)=={
        f'{tag}/external-{j}/result.json' for tag in ('wiki','play') for j in range(8)})
    result={}
    for tag,name,ref in [('wiki','wikitext',a.wiki),('play','shakespeare',a.play)]:
        old=read(ref/'quality.json',QUALITY_PINS[name])
        f,w,_=audited_windows(ref,a.lang,a.anchor,old['pins'],a.raw,old['seal'] if tag=='play' else None)
        ids=np.load(BytesIO(bound_bytes(ref/'panels/ids.npy',f['panel'],1<<20)),allow_pickle=False)
        hybrid=[];same=0
        for j,chunk in enumerate(np.split(ids,8)):
            key=f'{tag}/external-{j}/result.json';d=(a.study/key).parent
            data=read(d/'result.json',pins[key])
            hybrid+=check_external(d,data,chunk,f['chunks'][j],a.raw,layers=14)
            for i in range(2):
                p=d/str(i);piece=read(p/'report.json',data['parts'][i])
                check_placement(piece,14,bound_bytes(p/'stderr',piece['stderr'],1<<20).decode())
                if a.raw:
                    def predictions(path):
                        x=np.memmap(path,mode='r',dtype='<f4',shape=(32,64,32000))
                        return x.argmax(-1)
                    same+=int(np.count_nonzero(predictions(p/'logits.f32')==
                              predictions(ref/f'external-{j}'/str(i)/'logits.f32')))
        replay=placement_replay(w,hybrid)
        require(all(replay['ppl'][arm]==old['ppl'][arm] for arm in ('micro','staticmicro','dynamic472')))
        result[name]=dict(quality=QUALITY_PINS[name],panel=f['panel'],full_q4_ppl=old['ppl']['external'],
                          targets=32768,windows=512,**replay)
        if a.raw:result[name]['hybrid_full_top1_agree']=same
    return dict(ledger=a.pin,offloaded_layers=14,total_layers=33,raw_checked=a.raw,panels=result,
                total_gpu_cap_verified=False,speed_comparison=False)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    for k in ('study','wiki','play','lang','anchor'):p.add_argument(k,type=Path)
    p.add_argument('pin');p.add_argument('--raw',action='store_true')
    print(json.dumps(run(p.parse_args()),sort_keys=True,allow_nan=False))
