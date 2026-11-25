"""Recompute the ordered fio gate from the audited model SQEs and all eight raw jobs."""
import argparse
import json
from pathlib import Path
from audit_compact_budget import bound, read, require
from harpq.extent_runs import FIO_ORDER, paired_gate, replay_time
from harpq.integrity import sha256_file


def run(trace, jobs):
    trace = trace.resolve()
    report = read(trace/'extent.json')
    group = report['groups'][1]
    version = (jobs/'version').read_text().strip()
    require(group['group'] == 1 and group['bytes'] > 0 and version == 'fio-3.36', 'wrong replay target')
    hashes, ms = [], []
    for i, n in enumerate(FIO_ORDER, 1):
        log = bound(trace/f'warm-{n}.iolog', report['iolog'][str(n)])
        raw = jobs/f'{i}-{n}.json'
        obs = read(raw)
        require(obs['fio version'] == version and obs['global options']['allow_file_create'] == '0'
                and len(obs['jobs']) == 1, 'wrong fio configuration')
        ms.append(replay_time(obs['jobs'][0], str(log), group['bytes'], group['reads'][str(n)]))
        hashes.append(sha256_file(raw))
    return dict(fio=version, group=group, times_ms=ms, order=FIO_ORDER, decision=paired_gate(ms),
                raw_sha256=hashes, trace_audit=sha256_file(trace/'extent.json'))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('trace','jobs','output'):
        ap.add_argument('--'+name, type=Path, required=True)
    a=ap.parse_args()
    result=run(a.trace,a.jobs)
    with a.output.open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
    print(result['decision'])
