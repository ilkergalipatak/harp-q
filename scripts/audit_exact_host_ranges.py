"""Offline geometry and stock event brackets. No candidate latency or I/O."""
import argparse
import json
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_file
from harpq.v4_exact_host import host_ranges

LEDGERS = Path(__file__).resolve().parents[1]/'docs/evidence'


def ledger(name):
    return {n:h for h,n in (line.split() for line in (LEDGERS/name).read_text().splitlines())}


def verified(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'wrong source: {path.name}')
    return path


def runs(mask):
    return mask[..., 0].astype('i2') + np.count_nonzero(mask[..., 1:] & ~mask[..., :-1], axis=-1)


def summary(a):
    return dict(mean=float(np.mean(a)), p95=float(np.quantile(a,.95)), maximum=int(np.max(a)))


def panel(folder, name, pins):
    receipt = name+'/result.json'
    r = json.loads(verified(folder/receipt, pins[receipt]).read_text())
    pin = pins[name+'/witness.npz']
    if r['witness'] != pin:
        raise ValueError('unbound route archive')
    totals = {k:np.zeros((64,64),'i4') for k in ('exact_gpu_runs','host_runs','first_free_gpu_runs')}
    probes = []; histogram = np.zeros(113,'i8')
    with np.load(verified(folder/name/'witness.npz',pin),allow_pickle=False) as data:
        for i in range(32):
            key=f'L{i:02d}_'; all_paid=data[key+'paid']
            if all_paid.shape != (64,64,80) or all_paid.dtype != np.uint8:
                raise ValueError('invalid two-pass trace')
            ids = all_paid[...,:20].reshape(-1,20)
            if ids.max() >= 112 or np.any(np.diff(np.sort(ids,axis=-1),axis=-1)==0):
                raise ValueError('invalid up purchases')
            paid=np.zeros((len(ids),112),bool); np.put_along_axis(paid,ids,True,axis=-1)
            first_free = ~paid & (np.cumsum(~paid,axis=-1)<=16)
            host=np.zeros_like(paid)
            for j, row in enumerate(ids.tolist()):
                for lo,n in host_ranges(112,row,16):
                    host[j,lo:lo+n]=True
            if np.any(host & paid) or np.any(host.sum(1)!=16):
                raise ValueError('incomplete partition or paid group moved to host')
            gr=runs(~host); naive=runs(~first_free)
            if np.any(gr>naive):
                raise ValueError('avoidable GPU ranges')
            histogram += np.bincount(gr,minlength=len(histogram))
            for k,counts in [('exact_gpu_runs',gr),('first_free_gpu_runs',naive),('host_runs',runs(host))]:
                totals[k]+=counts.reshape(64,64)
            rank=data[key+'down60-twopass_ru']
            if sorted(rank.tolist())!=list(range(112)) or not np.array_equal(rank[:20],ids[16]):
                raise ValueError('rank and paid trace disagree on fixed probe')
            cold=np.zeros(112,bool); cold[rank[-16:]]=True
            probes.append([int(runs(~cold)), int(gr[16])])
    return dict(tokens=4096,layer_decisions=int(histogram.sum()),
                gpu_ranges_hist={str(i):int(v) for i,v in enumerate(histogram) if v},
                per_token={k:summary(v) for k,v in totals.items()},
                probe_gpu_runs_cold_vs_placement=np.sum(probes,axis=0).tolist(), source=pins[receipt])


def stock_clocks(folder, pins):
    result={}
    for row in (16,48):
        rel=f'history-r{row}-service-probe-4-1/data/result.json'
        r=json.loads(verified(folder/rel,pins[rel]).read_text())
        v=[s['profile']['cuda_ms'] for s in r['steps'][16:]]
        if len(v)!=48 or any(len(s[k])!=64 for s in v for k in ('parent_upload','ffn')):
            raise ValueError('wrong role or warm observation count')
        # In this warm placement both events occur in up/down pairs in layer order.
        result[str(row)]={k:float(np.mean([sum(s[k][::2]) for s in v])) for k in ('parent_upload','ffn')}
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('reuse','profile','out'):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    pins=ledger('mistral-v4-residual-cache.sha256')
    v={n:panel(a.reuse,n,pins) for n in ('reuse-screen','reuse-confirm')}
    v['stock_up_event_ms']=stock_clocks(a.profile,ledger('mistral-v4-service-profile.sha256'))
    with a.out.open('x') as f:
        json.dump(v,f,sort_keys=True,indent=2,allow_nan=False); f.write('\n')


if __name__=='__main__':
    main()
