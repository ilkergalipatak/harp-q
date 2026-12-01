"""Replay the preregistered same-weight selector controls and both external quality gates."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_down_cell_external import DEV, PACK, references, report as prior_report
from audit_mc1_selector_development import SCORES, audit as development
from audit_micro_teacher import ledger, read, require
from audit_micro_wire import GPU, MANIFEST, MAP, verify_admission
from harpq.lazy_experts import bound_bytes
from harpq.mc1_selector_contrast import arms, external, fixed_receipt, jobs

PRIOR = '8500173db53d90296347db8453f942a85e505768ce2829ce6311745a52b9bacb'
PRIOR_SCORES = '661c6cdb5e7a033c2ceb5688e131d293de96f6aeb5a7ff0e805978a89a7c4fc2'
RAW = '0d5d9fc06e3aed29512fa9fd4dede251d3a1dd0ccba685cad1cc37eee311521f'
DEV_SELECTOR = '70a05329450c5091d4665f63bff6d065c79bbd6e0d8563d79f5639c2063e5da6'
WORKER = '2d1abdd365eef69c5d7eca2214c5d5d8e4421234f617be6338915a9e4eadcb4c'


def identical(a, b):
    if a['scope'] == b['scope'] or any(a[k] != b[k] for k in ('batches', 'windows', 'down_depths')):
        raise ValueError('independent selector control did not reproduce every ordered selection, depth and loss')


def audit(d, exp, confirm, lang, anchor, pin, *, controls):
    previous = d/'external-v1'
    dev = read(d/'verified.json', DEV)
    require(dev['advance'] and dev['pack'] == PACK)
    dev_pins = ledger(d/'scores.sha256', SCORES)
    dev_scored = read(d/'cells/result.json', dev_pins['cells/result.json'])
    old = ledger(previous/'scores.sha256', PRIOR_SCORES)
    raw = read(previous/'raw-reference.json', RAW)
    prior = read(previous/'verified.json', PRIOR)
    require(prior['advance'] and prior['raw_reference'] == RAW and prior['receipts'] == PRIOR_SCORES)
    require(read(exp/'development.json', DEV_SELECTOR) == development(d))
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz', MAP, 2<<20)), allow_pickle=False) as fit:
        static = {str(i): fixed_receipt(s) for i,s in enumerate(fit['s'])}
    fixed_batch = next(b for b in dev_scored['batches'] if b['arm'] == 'staticmicro')
    require(set(static) == set(map(str, range(32))) and fixed_batch['selections'] == static
            and fixed_batch['calls'] == 224 and fixed_batch['dense_file_bytes'] == dev['aligned_bytes_per_forward'])
    roster = jobs()[:6] if controls else jobs()
    pins = ledger(exp/('controls.sha256' if controls else 'scores.sha256'), pin)
    paths = {f'{k}-{i}-{t}/result.json' for k,i,t in roster}
    require(set(pins) == paths | {'source.tgz'} and pins['source.tgz'] == WORKER)
    bound_bytes(exp/'source.tgz', WORKER, 1<<20)
    saved = {}; prior_dynamic = {}; scopes = set(); historical_scopes = set()
    for key, i, tag in roster:
        name = f'{key}-{i}-{tag}/result.json'
        v = read(exp/name, pins[name])
        oldname = f'{key}-{i}-cells/result.json'
        prev = read(previous/oldname, old[oldname])
        prior_dynamic[key,i] = prev['windows']['micro']
        historical_scopes.add(prev['scope'])
        verify_admission(GPU, v['idle'])
        arm, = arms(tag, i)
        require((v['selector_check'], v['mode'], v['role'], v['external'], v['chunk'], v['gpu'],
                 v['original'], v['map'], v['pack'], v['panel']) ==
                (tag, 'cells', 'down', key, i, GPU, MANIFEST, MAP, PACK, raw['sources'][key]['chunks'][i]))
        events = dict(row.split() for row in v['events'].splitlines())
        require(v['panel'] == prev['panel'] and v['boot'] == dev['boot'] and v['scope'].startswith('run-')
                and v['scope'] not in scopes and 0 < v['peak'] <= 4<<30 and events['oom'] == events['oom_kill'] == '0')
        scopes.add(v['scope'])
        require(v['down_depths'] == {arm:dev['down_depths']} and len(v['batches']) == 1 and set(v['windows']) == {arm})
        scores = np.array(v['windows'][arm], dtype='f8')
        require(scores.shape == (64,) and np.isfinite(scores).all() and (scores >= 0).all())
        if tag == 'dynamic':
            identical(v, prev)
        else:
            require(v['batches'] == [fixed_batch])
        if tag == 'repeat':
            identical(v, saved[key, i, 'fixed'])
        saved[key,i,tag] = v
    require(scopes.isdisjoint(historical_scopes))
    result = dict(controls_only=controls, workers=len(scopes), prior=PRIOR, development=DEV_SELECTOR,
                  scores=pin, pack=PACK, map=MAP, worker=WORKER, host_peak_max=max(v['peak'] for v in saved.values()),
                  registered_duplicate_matches=2, archived_dynamic_matches=2)
    if not controls:
        require(prior_report(d, confirm, lang, anchor, PRIOR_SCORES, RAW) == prior)
        checked, refs = references(confirm, lang, anchor, False)
        require(checked == raw)
        sources = {}
        for key in ('wiki','play'):
            dynamic = sum((prior_dynamic[key,i] for i in range(8)), [])
            fixed = sum((saved[key,i,'fixed']['windows']['staticmicro'] for i in range(8)), [])
            sources[key] = dict(windows=512, targets=32768,
                                **external(dynamic, fixed, refs[key][0]['external']))
        result.update(sources=sources, quality_gate=all(s['passes'] for s in sources.values()), timing=False)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('down','experiment','confirm','lang','anchor'):
        p.add_argument(k,type=Path)
    p.add_argument('pin'); p.add_argument('--controls',action='store_true')
    a = p.parse_args()
    print(json.dumps(audit(a.down,a.experiment,a.confirm,a.lang,a.anchor,a.pin,controls=a.controls),
                     sort_keys=True,allow_nan=False))
