"""Replay compact GPU operator receipts without importing CUDA or the model."""
import argparse
import json
import math
from pathlib import Path
import re

from audit_down_cell_external import PACK
from audit_micro_wire import GPU, read, require, verify_admission

LIB = 'd9d8c6c812ab274145f5ea67de01600cc4f3fb4f982e0d010c17ef9abc0a8461'
DIRECT = 'b693ac55b97eade8bb44a1ed2ec326e150fd4b9e59ce913ab8e414f29ec0432b'
QUALITY = '8500173db53d90296347db8453f942a85e505768ce2829ce6311745a52b9bacb'


def pair_layers(first, second, direct):
    require(first == second and set(first) == set(direct) ==
            {f'model.layers.{i}.mlp.down_proj' for i in (0, 1)})
    errors, rel = [], []
    for n, records in first.items():
        require(len(records) == 4 and [r['used'] for r in records] == [1, 2, 3, 4])
        bills = [[r['used'], r['read'], r['h2d']] for r in records]
        require(bills == direct[n]['prefixes'])
        for row in records:
            require(set(row['outputs']) == {'1', '4'})
            for r in row['outputs'].values():
                require(re.fullmatch('[0-9a-f]{64}', r['sha']) and math.isfinite(r['max_abs'])
                        and r['max_abs'] >= 0 and 0 <= r['max_row_rel'] <= 1e-5)
                errors.append(r['max_abs'])
                rel.append(r['max_row_rel'])
    return dict(unique_cases=len(errors), max_abs=max(errors), max_row_rel=max(rel))


def audit(root, pins):
    direct = read(root/'direct-replay/direct.json', DIRECT)
    quality = read(root/'external-v1/verified.json', QUALITY)
    require(direct['pack'] == quality['pack'] == PACK and direct['direct'] and quality['advance'])
    caps = []
    for g, pin in zip((2, 4), pins, strict=True):
        v = read(root/f'fused-v1/cap-{g}/result.json', pin)
        verify_admission(GPU, v['idle'])
        require((v['gpu'], v['gib'], v['library'], v['pack']) == (GPU, g, LIB, PACK)
                and v['events']['oom'] == v['events']['oom_kill'] == '0'
                and v['scope'].startswith('run-') and 0 < v['host_peak'] <= g<<30
                and 0 < v['torch_peak'] < 4096*14336*4)
        caps.append(v)
    a, b = caps
    require(a['boot'] == b['boot'] and a['scope'] != b['scope'])
    return dict(pack=PACK, library=LIB, pins=pins, host_peaks=[v['host_peak'] for v in caps],
                torch_peaks=[v['torch_peak'] for v in caps], **pair_layers(a['layers'], b['layers'], direct['layers']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('pins', nargs=2)
    a = p.parse_args()
    print(json.dumps(audit(a.root, a.pins), sort_keys=True, allow_nan=False))
