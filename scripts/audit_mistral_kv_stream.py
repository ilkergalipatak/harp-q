"""Verify native traffic and compare every logit against the prefill and suffix dense oracles."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_mistral_kv import prior_logits
from audit_mistral_signal import array, read
from harpq.integrity import sha256_file
from harpq.mistral_kv import catalog_cost, expected_counts, placement
from harpq.mistral_quality import RECEIPT_SHA


def audit(previous, root, native, pilot):
    h = read(root/'run.json')
    u = read(native/'report.json')
    manifest = pilot/'full/weights/manifest.json'
    if (sha256_file(pilot/'full/receipt.json') != RECEIPT_SHA or u['receipt'] != RECEIPT_SHA
            or u['manifest'] != read(pilot/'full/receipt.json')['manifest_sha256']
            or sha256_file(manifest) != u['manifest'] or u['library'] != h['library']
            or u['ids'] != h['ids'] or u['ids'] != sha256_file(previous/'inputs/fit.npy')):
        raise ValueError('wrong native experiment')
    cost = catalog_cost(read(manifest)['matrices'])
    if u['costs'] != cost:
        raise ValueError('changed stage geometry')
    results = {}
    for arm, control in [('both', 'prompt_attn'), ('delayed', 'w4')]:
        warm = prior_logits(previous, control)[0, :8]
        d = root/arm
        if sha256_file(d/'report.json') != h['reports'][arm]:
            raise ValueError('changed suffix source')
        suffix = array(d, 'logits', read(d/'report.json')['logits'])[0, :8]
        y = array(native, arm, u['hashes'][arm])
        ref = np.concatenate((warm, suffix))
        if (y.shape != (16, 32000) or y.dtype != np.float32 or not np.isfinite(y).all()
                or not np.isfinite(ref).all() or not np.array_equal(y.argmax(-1), ref.argmax(-1))
                or not np.allclose(y, ref, atol=.002, rtol=.002)):
            raise ValueError('native/dense parity failed: '+arm)
        events = [expected_counts(cost, placement(arm, t), t > 0) for t in range(16)]
        totals = {k: sum(e[k] for e in events) for k in events[0]}
        if (u['steps'][arm] != events or any(u['totals'][arm].get(k, 0) != v for k, v in totals.items())
                or u['totals']['both'] != u['totals']['delayed']):
            raise ValueError('unmatched actual packet plan')
        results[arm] = dict(elements=int(y.size), max_abs=float(np.abs(y-ref).max()), totals=totals)
    return dict(arms=results, report_sha256=sha256_file(native/'report.json'), dense_sha256=sha256_file(root/'run.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('previous', 'root', 'native', 'pilot', 'output'):
        p.add_argument('--'+k, type=Path, required=True)
    a = p.parse_args()
    r = audit(a.previous, a.root, a.native, a.pilot)
    with a.output.open('x') as f:
        json.dump(r, f, sort_keys=True, allow_nan=False)
    print(r, flush=True)
