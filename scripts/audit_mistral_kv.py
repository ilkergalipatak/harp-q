"""Independent NumPy loss and whole-vocabulary endpoint checks, with no GPU or KV files."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_mistral_signal import array, read, PROTOCOL
from harpq.integrity import sha256_file
from harpq.mistral_kv import ARMS, contrasts
from harpq.mistral_quality import RECEIPT_SHA, token_losses

TEMPORAL_SHA = 'a5a66197f9436e20e66086da494a39a243cbd52a0e5046bf219d8f37923efb43'


def prior_logits(previous, arm):
    path = previous/'temporal.json'
    if sha256_file(path) != TEMPORAL_SHA:
        raise ValueError('wrong historical run')
    d = previous/'temporal'/arm
    if sha256_file(d/'report.json') != read(path)['rows'][arm]['source_sha256']:
        raise ValueError('changed historical source')
    return array(d, 'logits', read(d/'report.json')['logits'])


def audit(previous, root):
    info = read(root/'run.json')
    proto = previous/'inputs/protocol.json'
    if (sha256_file(proto) != PROTOCOL or info['protocol'] != PROTOCOL or info['receipt'] != RECEIPT_SHA
            or info['source'] != TEMPORAL_SHA or info['ids'] != read(proto)['phases']['fit']['sha256']):
        raise ValueError('wrong source')
    ids = array(previous/'inputs', 'fit', info['ids'])
    norm = np.asarray(info['relative_l2_key_value'])
    if (ids.shape != (32, 129) or ids.dtype != np.int64 or norm.shape != (32, 2)
            or not np.isfinite(norm).all() or (norm < 0).any()):
        raise ValueError('wrong input or prompt history')
    report = dict(rows={}, controls={}, run_sha256=sha256_file(root/'run.json'))
    losses = {}
    for arm in ARMS:
        d = root/arm
        if sha256_file(d/'report.json') != info['reports'][arm]:
            raise ValueError('changed condition')
        r = read(d/'report.json')
        if r['arm'] != arm or r['calls'] != 224:
            raise ValueError('wrong condition')
        y = array(d, 'logits', r['logits'])
        nll = array(d, 'nll', r['nll'])
        if y.shape != (32, 120, 32000) or nll.shape != (32, 120) or nll.dtype != np.float32:
            raise ValueError('incomplete suffix scores')
        loss = token_losses(y, ids[:, 9:])
        if not np.allclose(loss, nll, rtol=2e-5, atol=2e-5):
            raise ValueError('GPU/CPU loss mismatch: '+arm)
        losses[arm] = loss
        report['rows'][arm] = dict(nll=float(loss.mean()), ppl=float(np.exp(loss.mean())),
              window_nll=loss.mean(axis=1).tolist(), targets=int(loss.size))
        if arm in ('base', 'both'):
            gold = prior_logits(previous, 'w4' if arm == 'base' else 'prompt_attn')[:, 8:]
            if gold.shape != y.shape or gold.dtype != np.float32:
                raise ValueError('incomplete full-sequence control')
            max_abs, flips = 0., 0
            for actual, ref in zip(y, gold, strict=True):
                if not np.allclose(actual, ref, rtol=.002, atol=.002):
                    raise ValueError('split/full-sequence control failed: '+arm)
                max_abs = max(max_abs, float(np.abs(actual-ref).max()))
                flips += int(np.count_nonzero(actual.argmax(-1) != ref.argmax(-1)))
            report['controls'][arm] = dict(max_abs=max_abs, argmax_flips=flips, elements=int(y.size))
    report['delta_nats'] = contrasts(losses)
    report['delayed_wins_vs_base'] = int(np.sum((losses['delayed']-losses['base']).mean(axis=1) < 0))
    report['delayed_wins_vs_early'] = int(np.sum((losses['delayed']-losses['both']).mean(axis=1) < 0))
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('previous', 'root', 'output'):
        p.add_argument('--'+k, type=Path, required=True)
    a = p.parse_args()
    r = audit(a.previous, a.root)
    with a.output.open('x') as f:
        json.dump(r, f, sort_keys=True, allow_nan=False)
    print(r['controls'], r['delta_nats'], flush=True)
