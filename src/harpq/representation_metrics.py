"""C2 FP64 local diagnostics; no fitting or full-model quality/performance claims."""
import numpy as np

from .calibration import projection_errors
from .quantization import _matrix_to_group_blocks
from .representation_diagnostic import CONDITIONS


def local_metrics(weights, approximation, inputs):
    result = projection_errors(weights,approximation,inputs)
    diagonal = result['diagonal_error_energy']
    result.update(full_to_diagonal_ratio=result['output_error_energy']/diagonal if diagonal>0 else None,
                  positive_weights=int(np.count_nonzero(np.asarray(weights)>0)),
                  negative_weights=int(np.count_nonzero(np.asarray(weights)<0)))
    return result


def _histogram(values):
    keys,counts = np.unique(values,return_counts=True)
    return {str(int(k)):int(n) for k,n in zip(keys,counts)}


def realized_statistics(pair, prefix):
    """Actually used codes and FP32 decoded sums per nonempty group, excluding padding.

    Endpoint use is not a clipping count. Different code pairs can decode to the same
    sum, especially for zero/equal scales. Scale ratios describe both stored stages.
    """
    if prefix not in (1,2) or isinstance(prefix,bool):
        raise ValueError('diagnostic prefix1/2 required')
    valid = np.zeros(pair.padded_shape,bool)
    valid[:pair.original_shape[0],:pair.original_shape[1]] = True
    mask = _matrix_to_group_blocks(valid,(128,128),128).reshape(-1,128)
    active = mask.any(axis=1)
    mask = mask[active]
    indices = pair.indices[:,active]
    scales = pair.scales[:,active].astype(np.float32)
    codes = indices[0] if prefix==1 else indices[0]*4+indices[1]
    offset = 2 if CONDITIONS[pair.condition][0]=='A' else 1.5
    decoded = np.zeros(mask.shape,np.float32)
    for stage in range(prefix):
        decoded += (indices[stage].astype(np.float32)-offset)*scales[stage,:,None]

    def counts(values):
        ordered = np.sort(np.where(mask,values,np.inf),axis=1)
        unique = np.isfinite(ordered[:,0]).astype(int)
        unique += np.sum((ordered[:,1:] != ordered[:,:-1]) & np.isfinite(ordered[:,1:]),axis=1)
        return _histogram(unique)

    ratio = scales[1,scales[0]>0].astype(np.float64)/scales[0,scales[0]>0]
    return dict(groups=int(active.sum()),valid_weights=int(mask.sum()),
        used_code_counts=counts(codes),unique_decoded_sum_counts=counts(decoded),
        endpoint_fraction=[float(np.count_nonzero(mask & ((indices[s]==0)|(indices[s]==3)))/mask.sum())
                           for s in range(prefix)],
        scale2_over_scale1=dict(min=float(ratio.min()) if ratio.size else None,
            median=float(np.median(ratio)) if ratio.size else None,
            max=float(ratio.max()) if ratio.size else None,undefined=int(np.count_nonzero(scales[0]==0))))
