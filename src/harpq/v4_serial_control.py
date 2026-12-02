"""Validate every position of a registered serial replay; exclude 16 warm-up steps."""
import numpy as np


def reduce_steps(rows, scores, *, positions=22):
    if (positions not in (22,64) or scores.shape!=(positions,32000) or scores.dtype!=np.float32 or not np.isfinite(scores).all()
            or len(rows)!=positions or any((pos,top)!=(i,int(scores[i].argmax())) or
                type(ns) is not int or ns<=0 for i,(pos,top,ns) in enumerate(rows))):
        raise ValueError('incomplete, non-finite, or nonmatching serial decode')
    ms=np.array([r[2] for r in rows[16:]])/1e6
    return [float(ms.mean()),float(np.percentile(ms,95))]
