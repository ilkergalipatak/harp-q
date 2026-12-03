"""Qualification only. No clock aggregation; no native or publication-reserve path."""
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from harpq.integrity import sha256_file as H
from harpq.mixtral_wsl import verify_admission
from confirmation_endpoint import pair, score_evidence
from prefill_confirmation import freeze
from reclaim_trial import scope_result
from host_extents import validate_host_step

CL = Path(os.environ['CL'])
ROOT = Path(os.environ['CQ'])
PIN = '6ead918c9b4a27aad639c333399c0f1c2997129c80e8a8031e6a7d7a637d7a14'
PARENT = '2d0d4739bca65aa1fd65741afd7c3f9f2c51624b5a84659a489f3fd40a556a92'
GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
MODES = ('base', 'serial', 'early')


def load(p):
    return json.loads(p.read_bytes())


def registration():
    assert ROOT.parent == CL and H(CL/'inputs.json') == PIN and H(CL/'report.json') == PARENT
    v = load(CL/'inputs.json')
    bank = Path(os.environ['I'])
    assert v['parent'] == PARENT and H(bank) == v['bank']
    assert v == dict(parent=PARENT, bank=v['bank'], **freeze(np.fromfile(bank, '<i8').reshape(64, 64)))
    return v


def run(block, mode):
    import run_cold_loan
    try:
        from harpq import lane_replication as panel
    except ImportError:
        import lane_replication as panel
    assert mode in MODES and Path.cwd() == ROOT/f'{block}.{mode}'
    rows = pair(registration()['inputs'], 0, block)
    seen = []
    def select(n):
        assert n == block % 4 and not seen
        seen.append(n)
        return rows
    # Only the data selector changes. The model, hooks, original bank hash,
    # warm-row oracle, read billing and score/KV production remain unchanged.
    with patch.object(panel, 'panel_rows', select):
        run_cold_loan.run(block % 4, mode, False)
    assert len(seen) == 1


def check(block, mode):
    v = registration()
    rows = (4, *pair(v['inputs'], 0, block))
    p = ROOT/f'{block}.{mode}'
    w = load(p/'worker.json')
    tag = f'base.{block%4}'
    parent = load(CL/'report.json')['cells'][tag]
    assert H(CL/tag/'worker.json') == parent['pins']['worker.json']
    old = load(CL/tag/'worker.json')
    for k in ('block','gpu','limit','inputs','old','panel','workers','startup','envelope','opened'):
        assert w[k] == old[k], k
    verify_admission(GPU, w['idle'])
    s = load(p/'scope.json')
    lim = scope_result(s['before'], s['after'])
    assert not any(lim[k] for k in ('over','high_events','max_events'))
    assert s['status'] == 0 and w['scope'] == s['after']['scope'] != old['scope']
    assert 0 < w['peak'] <= w['limit'] == 2560 << 20 and 0 < w['host'] <= lim['peak']
    board = [line.split(', ') for line in (p/'board.csv').read_text().splitlines()]
    assert board and all(u == GPU and m.isdecimal() for u,m in board)
    peak = max(int(m) for _,m in board)
    assert 0 < peak <= 2560 and w['gpu'] == GPU
    assert load(p/'cold-mode.json') == dict(mode=mode,counts=[] if mode=='base' else [32]*3,scope=w['scope'])
    for f in ('wave-mode.json','loan-mode.json'):
        ref = load(CL/tag/f)
        assert load(p/f) == dict(ref,scope=w['scope'])
        assert H(CL/tag/f) == parent['pins']['wave' if f.startswith('wave') else 'mode']
    pins, states = [], []
    for row, record, control in zip(rows, w['rows'], old['rows'], strict=True):
        assert record['row'] == row and record['warm'] == (row == 4)
        bill = uploads = calls = 0
        for j, x, y in zip(range(9), record['steps'], control['steps'], strict=True):
            expected = x['common'][0]+x['gates'][0]
            assert x['reserved'] <= w['peak'] and (x['guest'] >= expected if row==4 else x['guest']==expected)
            reference = y['hashes'] if row==4 else x['hashes']
            validate_host_step(dict(x,guest=expected), j, reference)
            assert x['pipeline'] == y['pipeline'] == ['ahead',7471104,448,416]
            bill += expected
            uploads += x['gates'][0]+x['projection_h2d'][0]
            calls += x['gates'][1]+x['common'][1]
            pins.append(x['hashes'][0])
            states.append(x['hashes'])
        assert (bill, calls, uploads) == (23234347008, 5888, 26438270976)
    with (p/'scores.f32').open('rb') as f:
        assert score_evidence(f, pins) == 27
    return dict(scope=w['scope'],rows=rows,states=states,board_mib=peak,host_bytes=lim['peak'],
                files={n:H(p/n) for n in ('scores.f32','worker.json','scope.json','board.csv',
                                            'cold-mode.json','wave-mode.json','loan-mode.json')})


def join(block):
    arms = {m:check(block,m) for m in MODES}
    assert len({v['scope'] for v in arms.values()}) == len(MODES)
    for v in arms.values():
        assert v['states'] == arms['base']['states'] and v['files']['scores.f32'] == arms['base']['files']['scores.f32']
    return dict(inputs=PIN,parent=PARENT,block=block,arms=arms,qualification_only=True)


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('require assertions')
    op, block, *rest = sys.argv[1:]; block=int(block)
    if op=='run' and len(rest)==1: run(block,rest[0])
    elif op=='check' and len(rest)==1: check(block,rest[0])
    elif op=='join' and not rest: print(json.dumps(join(block),sort_keys=True,allow_nan=False))
    else: raise ValueError('expected run, check or join')
