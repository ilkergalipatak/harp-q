"""Control-plane metadata for the fixed single-position W6/23 worker."""
import numpy as np


def routing_slots(selected, admitted):
    for seq in (selected, admitted):
        if list(seq) != sorted(set(seq)) or any(type(i) is not int or not 0 <= i < 112 for i in seq):
            raise ValueError("expected sorted, distinct physical bands")
    if len(selected) != 23 or not set(admitted).issubset(selected):
        raise ValueError("unexpected funded route")
    slots = np.full(112, -1, dtype='<i2')
    slots[admitted] = np.arange(len(admitted), dtype='<i2')
    return slots


def physical_exceptions(indices, words, perm, rows):
    """Translate logical row-major positions to physical order, retaining BF16 bits."""
    i, v, p = map(np.asarray, (indices, words, perm))
    c = p.size
    if (p.ndim != 1 or p.dtype.kind not in 'iu' or not np.array_equal(np.sort(p), np.arange(c))
            or rows <= 0 or not c or rows*c >= 2**32 or i.dtype.kind not in 'iu' or i.ndim != 1
            or v.shape != i.shape or v.dtype != '<u2' or np.any(i < 0) or np.any(i >= rows*c)
            or np.any(i[1:] <= i[:-1])):
        raise ValueError("invalid exact page or channel permutation")
    logical = i.astype('i8')
    physical = logical//c*c + np.argsort(p)[logical%c]
    order = np.argsort(physical)
    return physical[order].astype('<u4'), v[order]


def compare_logits(live, oracle, tokens, generated):
    x,y=(np.asarray(z) for z in (live,oracle))
    if (x.shape!=y.shape or x.ndim!=2 or x.shape[0] not in (19,27) or x.shape[1]<2 or
        x.dtype!=np.float32 or y.dtype!=np.float32 or not np.isfinite(x).all() or not np.isfinite(y).all()
        or len(tokens)!=len(x) or len(generated)!=len(x)-15 or any(type(i) is not int or not 0<=i<x.shape[1] for i in tokens+generated)
        or tokens[16:]!=generated[:-1] or x[15:].argmax(-1).tolist()!=generated):
        raise ValueError("invalid or non-self-fed history")
    x,y=x.astype('f8'),y.astype('f8')
    def nll(z):
        z=z[:-1];m=z.max(-1)
        return m+np.log(np.exp(z-m[:,None]).sum(-1))-z[np.arange(len(z)),tokens[1:]]
    absn=np.abs(nll(x)-nll(y))
    rel=np.linalg.norm(x-y,axis=1)/np.maximum(np.linalg.norm(y,axis=1),1e-12)
    same=generated==y[15:].argmax(-1).tolist()
    return {'pass':bool(same and rel.max()<=.005 and absn.mean()<=.03 and absn.max()<=.15),
            'greedy_match':same,'oracle_generated':y[15:].argmax(-1).tolist(),
            'max_relative_l2':float(rel.max()),'mean_abs_nll':float(absn.mean()),'max_abs_nll':float(absn.max()),
            'argmax_disagreements':np.flatnonzero(x.argmax(-1)!=y.argmax(-1)).tolist()}
