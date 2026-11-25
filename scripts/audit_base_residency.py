"""Offline audit of the preregistered Mistral W4 equal-budget experiment."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.streamed_protocol import compare


PROMPT = list(PROMPT_IDS)
RECEIPT = '3d0a3ec185d3794c723a30aa74b24adea90569635cc42e571431a5b68699b752'
REFERENCE = '1be855967387f9c7db62c23afa856c776bf700cfda4da6667996f6915f5b952b'
NATIVE_LOGITS = '34d9266b865f0f2c1fe94b7275f02bf89ef052d4121f4a580e9153bd1793d611'
ORDERS = ('zds', 'dsz', 'szd')
TRAFFIC = ('gpu_hits', 'ram_hits', 'ssd_physical', 'ssd_logical', 'weight_h2d')
COLD = (0, 0, 3795845120, 3708235776, 3708235776)
SELECTED = (1024, 1024, 3292528640, 3209072640, 3440828416)


def check_steps(arm, steps):
    if len(steps) != 7 or arm not in ('z', 'd', 's'):
        raise ValueError('wrong forward count or arm')
    for i, step in enumerate(steps):
        c = step['counts']
        if ((step['kv_bytes'], step['calls'], step['prefix']) != ((i+1)*262144, 224, 2)
                or (c['requests'], c['chunks'], c['status_d2h']) != (23552, 23552, 95104)):
            raise ValueError('wrong KV, prefix, projection or chunk coverage')
        traffic = tuple(c[k] for k in TRAFFIC)
        if i == 0 or arm == 'z':
            if traffic != COLD:
                raise ValueError('wrong cold/zero-cache traffic')
        elif arm == 's' and traffic != SELECTED:
            raise ValueError('selected base traffic differs from catalog prediction')
        if arm != 'd' and (c['gpu_evictions'] or c['ram_evictions']):
            raise ValueError('selective/zero paths must not evict')


def score(arms):
    def reduction(old, new):
        # A perfect control reuses every byte: zero baseline has no relative savings.
        return None if old == 0 else (old-new)*100/old
    d, s = arms['d']['warm'], arms['s']['warm']
    io = [reduction(a['ssd_physical'], b['ssd_physical']) for a,b in zip(d,s,strict=True)]
    h2d = [reduction(a['weight_h2d'], b['weight_h2d']) for a,b in zip(d,s,strict=True)]
    out = dict(ssd_reduction_pct=io, h2d_reduction_pct=h2d,
               equal_budget_traffic_gate=all(x is not None and x>=10 for x in io)
               and all(x is not None and x>0 for x in h2d))
    for control in ('d','z'):
        ratios = [reduction(a['median_itl_s'], b['median_itl_s'])
                  for a,b in zip(arms[control]['timings'],arms['s']['timings'],strict=True)]
        if ratios:
            out['vs_'+control]=dict(itl_reduction_pct=ratios, faster_every_round=all(x>0 for x in ratios))
    return out


def report(folder, arm, library, timed):
    r = json.loads((folder/'report.json').read_text())
    mem = r['native_memory']
    limit = 0 if arm == 'z' else 256 << 20
    if ((r['mode'], r['full'], r['traffic'], r['selective_base']) != ('stream', True, timed, arm == 's')
            or (r['budget'], r['prompt']) != ('zero' if arm == 'z' else 'split512', PROMPT)
            or (r['receipt_sha256'], r['library_sha256']) != (RECEIPT, library)
            or (mem['gpu_reserved'], mem['ram_reserved'], mem['gpu_slot'], mem['host_slot']) !=
               (limit, limit, 262144, 262144)):
        raise ValueError(f'wrong experiment identity or reservation: {folder}')
    check_steps(arm, r['steps'])
    return r


def audit(root, baseline, correctness_only):
    lib = sha256_file(root/'src/build/cuda/native/cuda/libharpq_torch_projection.so')
    ref = baseline/'model-ref'
    if sha256_file(ref/'logits.npy') != REFERENCE or sha256_file(baseline/'full/receipt.json') != RECEIPT:
        raise ValueError('changed baseline')
    rr = json.loads((ref/'report.json').read_text())
    reference = np.load(ref/'logits.npy', allow_pickle=False)
    runs, summary = {}, {}
    for arm in 'zds':
        d = root/('check-'+arm)
        s = runs[arm] = report(d, arm, lib, False)
        if sha256_file(d/'logits.npy') != NATIVE_LOGITS:
            raise ValueError('streaming logits changed')
        parity = compare(reference, np.load(d/'logits.npy', allow_pickle=False), rr['tokens'], s['tokens'], PROMPT)
        summary[arm] = dict(tokens=s['tokens'], max_abs=parity['max_abs'],
                            warm=[{k:step['counts'][k] for k in TRAFFIC} for step in s['steps'][1:]],
                            timings=[])
    for index, order in enumerate(() if correctness_only else ORDERS):
        for arm in order:
            d = root/f'time-{index}-{arm}'
            t = report(d, arm, lib, True)
            times = t['intervals_s']
            if (t['steps'] != runs[arm]['steps'] or t['tokens'] != runs[arm]['tokens'] or
                    (d/'logits.npy').exists() or len(times) != 4 or not all(np.isfinite(v) and v>0 for v in times)):
                raise ValueError(f'timing mismatch: {d}')
            summary[arm]['timings'].append(dict(round=index, intervals_s=times, median_itl_s=median(times[1:]),
                setup_s=t['setup_s'], allocated=t['peak_allocated'], rss_kib=t['rss_kib']))
    return dict(library_sha256=lib, receipt_sha256=RECEIPT, arms=summary, comparison=score(summary))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path); p.add_argument('baseline', type=Path)
    p.add_argument('--correctness-only', action='store_true'); p.add_argument('--output', type=Path)
    a=p.parse_args()
    data=json.dumps(audit(a.root,a.baseline,a.correctness_only),sort_keys=True,allow_nan=False)
    if a.output:
        with a.output.open('x') as f: f.write(data+'\n')
    print(data)
