"""The six comparable steady-state positions of the registered 22-position replay."""
import numpy as np


def reduce_steps(rows, scores):
    if (scores.shape!=(22,32000) or scores.dtype!=np.float32 or not np.isfinite(scores).all()
            or len(rows)!=22 or any((pos,top)!=(i,int(scores[i].argmax())) or
                type(ns) is not int or ns<=0 for i,(pos,top,ns) in enumerate(rows))):
        raise ValueError('incomplete, non-finite, or nonmatching serial decode')
    ms=np.array([r[2] for r in rows[16:]])/1e6
    return [float(ms.mean()),float(np.percentile(ms,95))]
