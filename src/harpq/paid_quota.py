"""Fit-only scale calibration and causal per-layer group purchase."""
import numpy as np


def gain_estimate(mean_error,mean_energy,current):
    if current.ndim!=3 or mean_error.shape!=mean_energy.shape or mean_error.shape!=current.shape[::2]:
        raise ValueError("inconsistent layers/groups")
    if any(not np.isfinite(x).all() or (x<0).any() for x in (mean_error,mean_energy,current)):
        raise ValueError("non-finite or negative signal")
    scale=np.divide(current,mean_energy[:,None],out=np.ones(current.shape,dtype=np.float64),
                    where=mean_energy[:,None]!=0)
    return mean_error[:,None]*scale


def with_quotas(scores,counts):
    if (scores.ndim!=3 or counts.shape!=(scores.shape[0],) or counts.dtype.kind not in "iu"
            or (counts<0).any() or (counts>scores.shape[-1]).any() or not np.isfinite(scores).all()):
        raise ValueError("invalid priorities or quotas")
    ranking=np.argsort(-scores.astype(np.float64),kind="stable",axis=-1)
    mask=np.zeros(scores.shape,dtype=bool)
    ranks=np.arange(scores.shape[2])<counts[:,None,None]
    np.put_along_axis(mask,ranking,np.broadcast_to(ranks,scores.shape),axis=-1)
    return mask
