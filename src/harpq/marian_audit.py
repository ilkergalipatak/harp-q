"""Replay a Marian study receipt without GPU, torch, model weights or tokenizer."""
import numpy as np


def audit_reads(arm, rows, n, fixed):
    if len(rows) != 6 or len(fixed) != 6 or not all(len(layer)==n for layer in rows):
        raise ValueError("incomplete decoder trace")
    file_bytes = h2d = 0
    for i, layer in enumerate(rows):
        for observed, chosen, extents in layer:
            if not (type(observed) is int and 0 <= observed < 8 and
                    chosen == (fixed[i] if arm=="static" else observed)):
                raise ValueError("wrong selection")
            bands = range(8) if arm=="full" else [chosen] if arm in ("static","dynamic") else []
            expected = [[b*40960, 40960, 32768] for b in bands]
            if extents != expected:
                raise ValueError("wrong optional file offset, size or transfer")
            file_bytes += sum(e[1] for e in extents)
            h2d += sum(e[2] for e in extents)
    return file_bytes, h2d


def sentence_nll(logits, ids, ends):
    if (logits.ndim != 2 or len(logits) != len(ids) or not ends or ends[-1] != len(ids)
            or np.any(np.diff([0, *ends]) <= 0) or min(ids) < 0 or max(ids) >= logits.shape[1]
            or not np.isfinite(logits).all()):
        raise ValueError("invalid score panel")
    means = []
    for start,end in zip([0,*ends[:-1]], ends):
        x = logits[start:end].astype("f8")
        x -= x.max(1, keepdims=True)
        loss = np.log(np.exp(x).sum(1)) - x[np.arange(end-start), ids[start:end]]
        means.append(float(loss.mean()))
    return means


def local_projection(x, w4, w6, bands, bias):
    """FP64 dense F.linear at identical x, one independently assembled matrix per band."""
    if w4.shape != w6.shape or x.shape != (len(bands), w4.shape[1]) or w4.shape[1]%8:
        raise ValueError("incompatible projection shape")
    out = np.empty((len(x), w4.shape[0]), dtype="f8")
    choices = np.asarray(bands)
    for b in np.unique(choices):
        # -1: base only; 8: all bands refined.
        if b < -1 or b > 8:
            raise ValueError("invalid band")
        weight = (w6 if b == 8 else w4).astype("f8")
        if 0 <= b < 8:
            width = weight.shape[1]//8
            sl = slice(b*width, (b+1)*width)
            weight[:, sl] = w6[:, sl]
        mask = choices == b
        out[mask] = x[mask].astype("f8") @ weight.T + bias
    return out
