"""Retrospective consequence of the eight-prompt gate, including failed requests."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_mc1_quarter import archive, audit, read, require
from harpq.lazy_experts import bound_bytes
from harpq.mc1_prefill_consequence import losses
from harpq.mc1_quarter import cases
from harpq.physical_cohort import panel


def report(root, midroot, confirm, lang, pin):
    q = read(root / 'verified.json', pin)
    require(q['scope_count'] == 48 and q == audit(root, midroot, confirm, lang, q['ledger']))
    pins = {name: h for h, name in (line.split() for line in
            bound_bytes(root / 'receipts.sha256', q['ledger'], 64 << 10).decode().splitlines())}
    panels = {k: panel(p / 'panels/ids.npy', k) for k, p in
              [('wiki', confirm), ('play', confirm / 'second-source-score-v1')]}
    oracle, results = {}, {}
    for tag, cap, row, src, arm, role in cases():
        rec = read(root / tag / 'result.json', pins[tag + '/result.json'])
        case = (src, row, arm)
        if role == 'oracle':
            f, h = 'issued.npz', rec['issued']
        else:
            f, h = 'own.npz', rec['panels']['own']['archive']
        scores, _ = archive(root / tag / f, h, 15 + len(q['periods'][tag]['tokens']))
        loss = losses(scores, panels[src][row])
        if role == 'oracle':
            oracle[case] = loss
            continue
        delta = loss - oracle[case]
        results[tag] = dict(positions=16, physical_nll=float(loss.mean()),
                            issued_nll=float(oracle[case].mean()), mean_delta=float(delta.mean()),
                            max_abs_target_delta=float(np.abs(delta).max()),
                            position_of_max=int(np.abs(delta).argmax()),
                            passed_issued_gate=q['periods'][tag]['passed'])
        if cap == 4:
            require(results[tag] == results[tag.replace('g4-', 'g2-', 1)])
    return dict(qualification=pin, distinct_targets=128, retrospective=True, periods=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'midroot', 'confirm', 'lang'):
        parser.add_argument(key, type=Path)
    parser.add_argument('pin')
    print(json.dumps(report(**vars(parser.parse_args())), sort_keys=True, allow_nan=False))
