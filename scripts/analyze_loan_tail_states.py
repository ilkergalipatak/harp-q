"""Descriptive split by HARP I/O state. Never classify the native engine as caching HARP packets."""
import json
import math
from pathlib import Path
from analyze_loan_phases import table
from audit_down_loan import H, jsonl, load
from residual_clock_strata import attribute


def audit(root):
    witness = load(root/'witness.json')
    path = root/'w.early/addresses.jsonl'
    assert H(path) == witness['arms']['early']['pins']['addresses.jsonl']
    physical = {}
    for row, j, _, _, reads, _ in jsonl(path):
        if not j:
            continue
        pair = tuple((sum(n for t, _, n in reads if t == k), sum(t == k for t, _, n in reads))
                     for k in ('coupled', 'tail'))
        assert (row, j) not in physical
        physical[row,j] = pair
    assert set(physical) == {(r,j) for r in (40,41) for j in range(1,9)}
    assert all(physical[40,j] == physical[41,j] for j in range(1,9))
    internal = load(root/'report.json')
    phases = load(root/'phases.json')
    assert H(root/'witness.json') == internal['witness'] and H(root/'report.json') == phases['parent']
    out = dict(phase_report=H(root/'phases.json'), witness=internal['witness'])

    def panel(report, directory, label, candidate, reference):
        c, r = table(report, candidate), table(report, reference)
        records = []
        for key, cell in report['cells'].items():
            if not key.startswith(candidate):
                continue
            p = directory/key/'worker.json'
            assert H(p) == cell['pins']['worker.json']
            for h in load(p)['rows']:
                if h['warm']:
                    continue
                row = h['row']
                for j, s in enumerate(h['steps'][1:], 1):
                    (coupled, n0), (terminal, n1) = physical[40,j]
                    # Cross-validate each uninstrumented step using the measured
                    # pipeline count and gates ledger; do not guess from latency.
                    assert s['pipeline'][2] == n0 == 448
                    assert s['gates'] == [coupled+terminal, n0+n1]
                    assert s['ns']/1e6 == c[row][1][j-1]
                    records.append((row, j, c[row][1][j-1], r[row][1][j-1], n1, terminal))
        result = attribute(records, set(range(40, 48)))
        assert math.isclose(result['decode_delta_per_request_ms'], phases[label]['mean_decode_sum_delta_ms'], abs_tol=1e-7)
        out[label] = result

    panel(internal, root, 'internal', 'early.', 'base.')
    if 'external' in phases:
        p = root/'external/report.json'
        assert H(p) == phases['external_pin']
        panel(load(p), root/'external', 'external', 'a', 'q')
    return out


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('evidence requires assertions')
    print(json.dumps(audit(Path.cwd()), sort_keys=True, allow_nan=False))
