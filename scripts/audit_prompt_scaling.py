"""CPU replay: frozen dense W4 logits, source IDs, measured native traffic and timing."""
import argparse
import json
from pathlib import Path

import numpy as np
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA
from harpq.scaling import checkpoint_table

PROTOCOL='9681bdb9e7091b160c159d34de9e7bcc8394e9bbd9f3bb3ee3f367c14e4ae82d'
FIT='bd70a1cc6b8da8d3d5bb7c2d982791ccd102b56a2fd5517d0a657de4dec6f1f4'


def read(p): return json.loads(p.read_text())


def bound(p, digest):
    if sha256_file(p)!=digest:raise ValueError('changed evidence: '+str(p))
    return p


def compare(x,y):
    if (x.shape!=y.shape or x.dtype!=np.float32 or y.dtype!=np.float32 or
            not np.isfinite(x).all() or not np.isfinite(y).all() or
            not np.allclose(x,y,atol=.002,rtol=.002)):
        raise ValueError('incomplete/non-finite/different reference logits')
    matches=int(np.count_nonzero(x.argmax(-1)==y.argmax(-1)))
    if matches!=len(x):raise ValueError(f'argmax mismatch: {matches}/{len(x)}')
    return dict(elements=x.size,max_abs=float(np.abs(x-y).max()),argmax_matches=matches)


def audit(a):
    meta=read(bound(a.signal/'inputs/protocol.json',PROTOCOL))
    ids=np.load(bound(a.signal/'inputs/fit.npy',meta['phases']['fit']['sha256']),allow_pickle=False)[0,:128]
    fit=read(bound(a.signal/'fit.json',FIT))
    path=a.signal/'fit/w4'
    dense=read(bound(path/'report.json',fit['rows']['w4']['source_sha256']))
    gold=np.load(bound(path/'logits.npy',dense['logits']),mmap_mode='r',allow_pickle=False)[0]
    if gold.shape!=(128,32000) or dense['receipt']!=RECEIPT_SHA or dense['protocol']!=PROTOCOL:
        raise ValueError('unexpected oracle')
    runs={};raw={}
    for name,width,lib in [('serial',1,a.old_library),('group',8,a.library),('functional8',8,a.library)]:
        p=a.root/name;r=read(p/'report.json')
        if ((r['width'],r['library'],r['receipt'],r['device'])!=(width,sha256_file(lib),RECEIPT_SHA,'NVIDIA GeForce RTX 4090')
                or r['ids']!=ids.tolist() or r['occupied']!=[256<<20,256<<20] or len(r['decode'])!=3):
            raise ValueError('wrong run identity or packet occupancy')
        raw[name]=y=np.load(bound(p/'logits.npy',r['logits']),allow_pickle=False)
        if y.shape!=(131,32000) or r['tokens']!=y[127:].argmax(-1).tolist():
            raise ValueError('incomplete greedy continuation')
        ck=checkpoint_table(r['launch_ns'],r['ready_ns'],r['steps'],width=width)
        if ck!=r['checkpoints'] or any(c['token']!=y[c['length']-1].argmax() for c in ck):
            raise ValueError('checkpoint token or time changed')
        for i,s in enumerate(r['steps']+r['decode']):
            warm=int(i!=0)
            expected=dict(requests=23552,chunks=23552,gpu_hits=1024*warm,ram_hits=1024*warm,
                          gpu_evictions=0,ram_evictions=0,status_d2h=95104,
                          ssd_physical=3795845120-503316480*warm,weight_h2d=3708235776-267407360*warm,
                          ssd_logical=3708235776-499163136*warm)
            if s['counts']!=expected:raise ValueError('unexpected packet path')
        ends=[r['steps'][-1]['end_ns']]+[s['end_ns'] for s in r['decode']]
        decode=[b-a for a,b in zip(ends,ends[1:])]
        if min(decode)<=0:raise ValueError('invalid decode time')
        runs[name]=dict(checkpoints=ck,decode_ns=decode,tokens=r['tokens'],dense_parity=compare(y[:128],gold),
                        decode_ssd_bytes_per_token=3292528640,torch_peak=r['torch_peak'],
                        native_peaks=r['native_peaks'],source=sha256_file(p/'report.json'))
    return dict(runs=runs,native_parity=compare(raw['group'],raw['serial']),
                repeat_parity=compare(raw['group'],raw['functional8']),protocol=PROTOCOL)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','signal','old-library','library','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();out=audit(a)
    with a.output.open('x') as f:json.dump(out,f,sort_keys=True,allow_nan=False)
    print('dense/native/repeat and traffic passed:',out['native_parity'],flush=True)
