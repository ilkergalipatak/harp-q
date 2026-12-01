"""Sensitivity companion. Without --history it cannot read any incremental decode scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from harpq.lazy_experts import bound_bytes
from harpq.mc1_decode_history import LONG, PHYSICAL, decide, replay_equal
from harpq.mc1_deployment32 import ROWS
from harpq.mc1_history_shape import history_suffix, paired_summary, shape_terms
from harpq.mc1_long_positions import disclose
from audit_micro_teacher import ledger, require


def load(p, digest):
    return json.loads(bound_bytes(p, digest, 8 << 20))


def report(short, long_dir, history=None):
    earlier = load(short, PHYSICAL)
    long = load(long_dir/'verified.json', LONG)
    require(long['physical'] == PHYSICAL)
    pins = ledger(long_dir/'workers.sha256', long['workers'])
    q4 = load(long_dir/'q4-losses.json', long['q4'])
    keys = ('wiki', 'play')
    require(set(pins) == {f'{k}-{j}-targets/result.json' for k in keys for j in range(8)})
    result = dict(short=PHYSICAL, dense=LONG, history=None, secondary=True, sources={})
    if history:
        path, digest = history
        current = load(Path(path), digest)
        require(current['qualification'] is True and current['physical'] == PHYSICAL and
                current['long'] == LONG and current['timing'] is False and
                current['quality_gate'] is not None and replay_equal(decide(current['rows']), current['quality_gate']))
        result['history'] = digest
    for key in keys:
        # Take suffixes only after verifying all 64-target dense scoring windows.
        targets = []
        for j in range(8):
            name = f'{key}-{j}-targets/result.json'
            v = load(long_dir/name, pins[name])
            require(v['external'] == key and v['chunk'] == j)
            targets.append(disclose(v['target_losses'], v['windows']['micro']))
        h = np.vstack(targets)[list(ROWS), 16:]
        q = np.asarray(q4[key])
        require(q.shape == (512, 64) and np.isfinite(q).all() and q.min() >= 0)
        q = q[list(ROWS), 16:]
        ref = paired_summary(h-q)
        require(abs(ref['mean_nll'] - long['sources'][key]['selected']['suffix']) <= 1e-12)
        short_ref = paired_summary([earlier['periods'][f'g2-d{i:03}-{key}']['position_deltas'] for i in ROWS], 16)
        require(np.allclose(short_ref['block_means'], earlier['summary'][key]['blocks'], rtol=0, atol=1e-12))
        record = dict(short_control=short_ref, dense_suffix=ref)
        if history:
            data = [history_suffix(current['rows'][f'g2-h{i:03}-{key}'], i, hi, qi)
                    for i, hi, qi in zip(ROWS, h, q, strict=True)]
            d, hs, qs = map(np.asarray, zip(*data))
            record['streamed_suffix'] = paired_summary(d)
            require(np.allclose(record['streamed_suffix']['block_means'],
                                current['quality_gate']['sources'][key]['blocks'], rtol=0, atol=1e-12))
            record['shape_terms'] = shape_terms(h, q, d, hs, qs)
        result['sources'][key] = record
    return result


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('short', type=Path, help='verified 16-wide report')
    args.add_argument('long_dir', type=Path, help='sealed dense 64-wide evidence')
    args.add_argument('--history', nargs=2, metavar=('PANEL_VERIFIED', 'SHA256'))
    print(json.dumps(report(**vars(args.parse_args())), allow_nan=False, sort_keys=True))
