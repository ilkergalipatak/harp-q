"""Window-paired native Q2_K importance study, not a HARP serving decision."""
import numpy as np


def _compare(rows, pairs):
    x = {k: np.asarray(v, dtype='f8') for k,v in rows.items()}
    if any(r.shape != (64,) or not np.isfinite(r).all() or r.min() < 0 for r in x.values()):
        raise ValueError('expected 64 finite development window means per arm')
    draws = np.random.default_rng(620476).integers(64, size=(10000,64))
    def paired(a,b):
        d = x[a]-x[b]
        pct = lambda n: float(100*np.expm1(n))
        return dict(point_pct=pct(d.mean()), upper95_pct=pct(np.quantile(d[draws].mean(1),.95)),
                    halves=[pct(h.mean()) for h in np.split(d,2)], wins=int((d<0).sum()))
    out = dict(ppl={k:float(np.exp(r.mean())) for k,r in x.items()})
    for a,b in pairs:
        out[f'{a}_vs_{b}'] = paired(a,b)
    return out


def _worst(effect):
    return max(effect['upper95_pct'], *effect['halves'])


def decide(rows):
    """Compare 64 suffix-mean NLLs per arm; rows, not tokens, are resampled."""
    if set(rows) != {'plain','flat','diag','q4'}:
        raise ValueError('expected four importance arms')
    out = _compare(rows,[('diag','flat'),('diag','plain'),('diag','q4'),('flat','plain'),
                         ('plain','q4'),('flat','q4')])
    out['activation_gain'] = max(_worst(out['diag_vs_flat']), _worst(out['diag_vs_plain'])) < 0
    out['advance'] = out['activation_gain'] and _worst(out['diag_vs_q4']) <= 1.
    return out


def role_decision(gate,flat,q4):
    """Require both a role-specific gain and the unchanged external margin."""
    out = _compare(dict(gate=gate,flat=flat,q4=q4), [('gate','flat'),('gate','q4')])
    out['advance'] = _worst(out['gate_vs_flat']) < 0 and _worst(out['gate_vs_q4']) <= 1.
    return out


def prefix_choice(early_gate,early_flat,gate,flat,q4):
    """Choose an entire suffix from observed tokens; oracle is diagnostic only."""
    pg,pf = (np.asarray(r,'f8') for r in (early_gate,early_flat))
    if any(r.shape!=(64,) or not np.isfinite(r).all() or r.min()<0 for r in (pg,pf)):
        raise ValueError('incomplete prompt observations')
    g,f = (np.asarray(r,'f8') for r in (gate,flat))
    if g.shape!=(64,) or f.shape!=(64,) or not np.isfinite([g,f]).all() or min(g.min(),f.min())<0:
        raise ValueError('incomplete suffix observations')
    use = pg<pf
    out = _compare(dict(chosen=np.where(use,g,f),oracle=np.minimum(g,f),flat=f,q4=q4),
                   [('chosen','flat'),('chosen','q4'),('oracle','q4')])
    out['gate_histories'] = int(use.sum())
    out['correct_role'] = int(np.count_nonzero(use==(g<f)))
    return out
