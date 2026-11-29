"""The two residual summands immediately upstream of the block-1 router."""
import numpy as np
from itertools import product


def expert62_cube(quant, bf):
    """Mask bits select BF sources for raw E6, raw E2, and the entire [6,2] gate pair."""
    src = (quant, bf)
    cells = {}
    for i, j, k in product((0, 1), repeat=3):
        w6, w2 = src[k][2]
        # HF dispatches ascending expert IDs; do not weight a vector before selecting it.
        cells[f'{i}{j}{k}'] = src[j][1] * w2 + src[i][0] * w6
    return cells


def route_grid(bf, quant):
    bx, ba = bf
    qx, qa = quant
    return dict(quantized=(qx, qa), fix_block0=(bx, qa),
                fix_attention=(qx, ba), both=(bx, ba))


def block0_grid(embedding, bf, quant):
    """Cross captured attention/MoE outputs, preserving the decoder's two residual adds."""
    ba, bm = bf
    qa, qm = quant
    return {name: (embedding + a) + m for name, a, m in (
        ('quantized', qa, qm), ('fix_attention', ba, qm),
        ('fix_experts', qa, bm), ('both', ba, bm))}


def route_oracle(x, a, scale, gate, epsilon):
    """FP64 reference; the two pre-normalization margins add before division."""
    x, a, scale, gate = (np.asarray(v, dtype=np.float64) for v in (x, a, scale, gate))
    if (x.ndim != 1 or not x.size or a.shape != x.shape or scale.shape != x.shape or
            gate.shape != (8, x.size) or not np.isfinite(epsilon) or epsilon <= 0 or
            not all(np.isfinite(v).all() for v in (x, a, scale, gate))):
        raise ValueError('invalid router inputs')
    residual = x + a
    logits = gate @ (scale * residual / np.sqrt(np.mean(residual**2) + epsilon))
    direction = (gate[3] - gate[2]) * scale
    return logits, (float(direction @ x), float(direction @ a))
