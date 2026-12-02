"""Offline audit of the two cold-up physical replays; no torch or weights."""
import argparse
import json
from itertools import groupby
from pathlib import Path

import numpy as np

from audit_ffn_floor import scope
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.qsmall import admission_limits


SOURCE = 'd7e1020ab522eec2a1b69c567c9d4ca138346ae0ec963d6e9348bd04d6f2fdec'
FRAME, BODY, LEAF, CHILD = (p*4096 for p in (37, 36, 35, 34))
COUNTERS = ('guest', 'h2d', 'optional_guest', 'optional_h2d')


def check_role(row, gate, gib):
    layer, skip = row['i'], row['skip']
    if (layer not in range(32) or skip not in (0, 16) or gib not in (2, 4)
            or gate.shape != (112, 128) or not np.isfinite(gate).all()):
        raise ValueError('unknown role')
    power = np.square(gate.astype('f8')).sum(1)
    rank = sorted(range(112), key=lambda k: (-power[k], k))
    ids = sorted(rank[:112-skip])
    if (row['kept'] != ids or row['paid'] != rank[:20] or
            any(type(row[k]) is not int for k in COUNTERS) or
            row['h2d'] != len(ids)*BODY or row['optional_h2d'] != 20*CHILD or
            row['optional_guest'] < 20*LEAF or row['optional_guest'] % 4096):
        raise ValueError('unexpected purchase or byte bill')
    expected = []
    if gib == 2 and layer != 0:
        for _, group in groupby(enumerate(ids), key=lambda pair: pair[1]-pair[0]):
            run = list(group)
            expected.append([run[0][1], len(run)])
    if ([x[:2] for x in row['reads']] != expected
            or any(len(x) != 3 or type(x[2]) is not int or x[2] < x[1]*FRAME
                   or x[2] % 4096 for x in row['reads'])
            or row['guest'] != sum(x[2] for x in row['reads'])):
        raise ValueError('wrong physical read ranges or charges')


def audit(root, screen):
    if sha256_file(screen/'result.json') != SOURCE:
        raise ValueError('wrong original quality run')
    source = json.loads((screen/'result.json').read_text())
    if sha256_file(screen/'witness.npz') != source['witness']:
        raise ValueError('unbound reference')
    result = {}; outputs = []; scopes = {source['scope']}
    with np.load(screen/'witness.npz', allow_pickle=False) as w:
        for gib in (2, 4):
            folder = root/f'cold-replay-v1-{gib}'
            r = json.loads((folder/'result.json').read_text())
            scope(r)
            if ((r['source'], r['bank'], r['gib']) != (SOURCE, VBANK, gib)
                    or r['scope'] in scopes or r['host_peak'] > gib << 30
                    or not 0 < r['gpu_peak'] <= r['cap'] == admission_limits(gib)[2]
                    or r['resident'] != (1 if gib == 2 else 32)*112*BODY
                    or r['setup_guest'] < 32*112*FRAME or r['table_guest'] < 4096
                    or r['root_payload'] != 112*32*32 or not 0 <= r['max_relative'] <= 3e-5
                    or sha256_file(folder/'up.npz') != r['outputs']):
                raise ValueError('wrong source, envelope, setup or outputs')
            scopes.add(r['scope']); outputs.append(r['outputs'])
            order = [(j, skip, i) for j, skips in enumerate(((0, 16), (16, 0)))
                     for skip in skips for i in range(32)]
            if [(v['j'], v['skip'], v['i']) for v in r['records']] != order:
                raise ValueError('invalid probe order, duplicate or missing layer')
            bills = {f'{j}:s{s}': dict.fromkeys((*COUNTERS, 'read_calls'), 0)
                     for j in range(2) for s in (0, 16)}
            with np.load(folder/'up.npz', allow_pickle=False) as a:
                keys = {f'P{i}_s{s}_{j}_up' for j, s, i in order}
                if set(a.files) != keys or len(a.files) != len(keys):
                    raise ValueError('incomplete output inventory')
                for row in r['records']:
                    j, skip, i = row['j'], row['skip'], row['i']
                    tag = f'P{i}_s{skip}_{j}_'
                    check_role(row, w[tag+'gate'].reshape(112, 128), gib)
                    mask = w[tag+'mask']
                    y = a[tag+'up']; ref = w[tag+'up'].reshape(112, 128).astype('f8')
                    if (mask.dtype != bool or np.flatnonzero(mask).tolist() != row['kept']
                            or y.shape != ref.shape or y.dtype != np.float32
                            or np.count_nonzero(y[~mask])):
                        raise ValueError('wrong output layout or nonzero skipped group')
                    relative = np.linalg.norm(y-ref)/max(1e-12, np.linalg.norm(ref))
                    if not 0 <= relative <= 3e-5:
                        raise ValueError('output does not match independent quality run')
                    bill = bills[f'{j}:s{skip}']
                    for k in COUNTERS:
                        bill[k] += row[k]
                    bill['read_calls'] += len(row['reads'])
            delta = [{k: bills[f'{j}:s0'][k]-bills[f'{j}:s16'][k]
                      for k in bills['0:s0']} for j in range(2)]
            result[str(gib)] = dict(probes=bills, savings_by_probe=delta,
                                    setup_guest=r['setup_guest'], table_guest=r['table_guest'],
                                    max_relative=r['max_relative'], receipt=sha256_file(folder/'result.json'))
    if outputs[0] != outputs[1]:
        raise ValueError('different numerical replay across envelopes')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root', 'screen', 'out'):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    report = audit(a.root, a.screen)
    with a.out.open('x') as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write('\n')
