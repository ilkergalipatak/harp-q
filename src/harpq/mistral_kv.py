"""Frozen interventions on an eight-token GPU prompt history. No active KV is serialized."""
import numpy as np

from .chunk_codec import ChunkLayout
from .mistral_mixed import PROJECTIONS
from .mistral_signal import WARM, prefix

ARMS = ('base', 'keys', 'values', 'both', 'early_layers', 'late_layers', 'delayed')


def assemble(keys, values, layer, arms, concatenate):
    """First half of each tensor is W4, second is the experimental prompt, same row order."""
    if (not 0 <= layer < 32 or not arms or set(arms) - set(ARMS) or keys.shape != values.shape
            or not keys.shape or keys.shape[0] == 0 or keys.shape[0] % 2):
        raise ValueError('invalid prompt-history branch layout')
    mid = keys.shape[0] // 2
    def select(tensor, component):
        pieces = []
        for arm in arms:
            donor = (arm in ('both', component) or arm == ('early_layers' if layer < 2 else 'late_layers'))
            pieces.append(tensor[mid:] if donor else tensor[:mid])
        return concatenate(pieces)
    return select(keys, 'keys'), select(values, 'values')


def placement(arm, position):
    """Executable policies only: identical residuals on positions 0..7 or 8..15."""
    if type(position) is not int or position < 0 or arm not in ('base', 'both', 'delayed'):
        raise ValueError('not an executable position policy')
    promote = (arm == 'both' and position < WARM) or (arm == 'delayed' and WARM <= position < 2*WARM)
    return 'attn' if promote else 'w4'


def catalog_cost(entries):
    if len(entries) != 224 or {e['id'] for e in entries} != PROJECTIONS:
        raise ValueError('incomplete pinned catalog')
    costs = {p: [0, 0, 0] for p in ('w4', 'attn')}
    for e in entries:
        layout = ChunkLayout(tuple(e['original_shape']), e['group_size'], e['total_stage_count'],
                             e['chunk_tile_columns'])
        if layout.stage_count != 4:
            raise ValueError('incomplete stage geometry')
        for c in layout.chunks():
            for p, total in costs.items():
                count = prefix(p, e['id'])
                total[0] += count
                total[1] += count*c.logical_bytes
                total[2] += count*c.physical_bytes
    return costs


def expected_counts(costs, policy, warm):
    """Pinned Mistral v2, 256+256 MiB selective base, batch one; not a general cache model."""
    requests, logical, physical = costs[policy]
    return dict(requests=requests, chunks=requests, gpu_hits=1024*warm, ram_hits=1024*warm,
                ssd_physical=physical-503316480*warm, ssd_logical=logical-499163136*warm,
                weight_h2d=logical-267407360*warm, status_d2h=4*(224+requests),
                gpu_evictions=0, ram_evictions=0)


def contrasts(losses):
    if set(losses) != set(ARMS) or any(v.shape != (32, 120) or not np.isfinite(v).all()
                                      for v in losses.values()):
        raise ValueError('incomplete paired suffix scores')
    b, k, v, kv, e, l, d = (losses[a] for a in ARMS)
    return {name: float(values.mean()) for name, values in
            dict(keys=k-b, values=v-b, both=kv-b, kv_interaction=kv-k-v+b,
                 early_layers=e-b, late_layers=l-b, layer_interaction=kv-e-l+b,
                 delayed_minus_base=d-b, delayed_minus_early=d-kv).items()}
