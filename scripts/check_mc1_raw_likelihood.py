"""Outcome check from raw logits, never score a partially completed history panel."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import numpy as np

from audit_mc1_deployment32 import index, panel_inputs
from harpq.lazy_experts import bound_bytes
from harpq.mc1_decode_history import LONG, PHYSICAL
from harpq.mc1_likelihood_check import block_bound, check_losses, shifted_nll

SEED = '9d2ed8d62c3c214f3911992eae8ce1e35d63809fc76e04d7727a66a4daaa2239'
OVERLAY = 'ce39ed90afea25b1c0eaaeee7b39c59bc863483849d01a96c1138b084cde72b0'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, pin):
    return json.loads(bound_bytes(path, pin, 8 << 20))


def check(work, pin, confirm, sentinel=None):
    final = read(work/'verified.json', pin)
    full = pin != SEED
    gate = final['quality_gate']
    require(final['qualification'] is True and final['physical'] == PHYSICAL and final['long'] == LONG
            and final['timing'] is False, 'wrong parent study')
    indices = range(7, 512, 16) if full else [7]
    sources = ('wiki', 'play')
    tags = [f'g2-h{i:03}-{k}' for i in indices for k in sources]
    if full:
        require(sentinel is not None and final['sentinel'] == SEED and final['overlay'] == OVERLAY
                and gate['targets'] == 3072 and set(gate['sources']) == set(sources)
                and set(final['rows']) == set(tags), 'need the complete audited 64-prompt panel')
    else:
        require(sentinel is None and gate is None and set(final['rows']) == set(sources), 'wrong sentinel')
    tapes = panel_inputs(confirm)
    paths = [(work, final)] if not full else [(sentinel, read(sentinel/'verified.json', SEED)), (work, final)]
    suffix = {k: [] for k in sources}
    worst = 0.
    for root, report in paths:
        first = report['quality_gate'] is None
        pins = index(root/'receipts.sha256', report['receipts'])
        qrec = read(root/'q4/source.json', pins['q4/source.json'])['runs']
        qfiles = {x['tag']: x for x in qrec}
        expected = list(sources) if first else tags[2:]
        expected_order = [t+'-r0' for t in expected] + [t+'-r1' for t in reversed(expected)]
        require([x['tag'] for x in qrec] == expected_order, 'missing or reordered Q4 controls')
        for i in ([7] if first else range(23, 512, 16)):
            for k in sources:
                t = f'g2-h{i:03}-{k}'
                row = final['rows'][t if full else k]
                require(row['row'] == i, 'wrong prompt identity')
                tr = read(root/t/'result.json', pins[t+'/result.json'])['panels']['teacher']
                raw = bound_bytes(root/t/'teacher.npz', tr['archive'], 12 << 20)
                with np.load(BytesIO(raw), allow_pickle=False) as f:
                    logits = f['logits']
                require(logits.shape == (64, 32000), 'wrong HARP logit geometry')
                ids = tapes[k][i]
                payload = sha256(' '.join(map(str, ids[:64])).encode('ascii')).hexdigest()
                h = shifted_nll(logits, ids)
                tag = k if first else t
                for order in (0, 1):
                    key = f'{tag}-r{order}'
                    rec = qfiles[key]
                    require(rec['input'] == payload and rec['raw'] == qfiles[tag+'-r0']['raw'],
                            'wrong Q4 history or nonidentical order controls')
                    buf = bound_bytes(root/'q4'/(key+'.f32'), rec['raw'], 64*32000*4)
                    if order == 0:
                        q = shifted_nll(np.frombuffer(buf, '<f4').reshape(64, 32000), ids)
                worst = max(worst, check_losses(h, q, row))
                suffix[k].append((h-q)[16:])
    bounds = {k: block_bound(v) for k, v in suffix.items()} if full else None
    if full:
        for k, v in bounds.items():
            g = gate['sources'][k]
            require(all(abs(v[key]-g[key]) <= 1e-12 for key in ('mean', 'upper'))
                    and g['pass'] is v['pass'], 'bootstrap disagreement')
        require(gate['advance'] is all(v['pass'] for v in bounds.values()), 'joint gate disagreement')
    return dict(report=pin, prompts=len(tags), scored_positions=64*len(tags),
                decode_targets=48*len(tags), max_nll_error=worst, bounds=bounds,
                mean_decode_delta={k: math.fsum(np.ravel(v))/(48*len(v)) for k, v in suffix.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('pin')
    p.add_argument('confirm', type=Path)
    p.add_argument('--sentinel', type=Path, help='required for the full panel')
    print(json.dumps(check(**vars(p.parse_args())), sort_keys=True, allow_nan=False))
