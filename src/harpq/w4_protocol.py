"""Frozen B1 data selection. NumPy only; no model or optional torch imports."""
import hashlib
from itertools import combinations

import numpy as np

SEEDS = (20261103, 20261104, 20261105)
UPSTREAM_COMMIT = '2d65066eeb06a5c9ff5184d8cebdf33662c67faf'
UPSTREAM_HASHES = {
    'gptq.py': 'bb47468cc2c788577562751de414d76eeb9968ff1c6098e21153557ef3d154c7',
    'quant.py': '211528568b962b868d20fc58b55200b615f41ebd9f36b4d2d7e4a196a095ea5a',
    'LICENSE': 'c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4',
}
GPTQ_SETTINGS = dict(bits=4, groupsize=128, perchannel=True, sym=False, mse=False,
                     blocksize=128, percdamp=0.01, actorder=True, static_groups=True)


def token_hash(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype='<i8').tobytes()).hexdigest()


def diagnostic_rows(total):
    if isinstance(total, (bool, np.bool_)) or not isinstance(total, (int, np.integer)) or total < 1:
        raise ValueError('positive total token count required')
    return np.linspace(0, total-1, min(256, total), dtype=np.int64)


def conditions():
    return ['fp16', 'legacy2', 'c1diag2', 'rtn4', 'grid_rtn4'] + [
        name for seed in SEEDS for name in
        [*(f'harpq{p}_{seed}' for p in range(1, 5)), f'gptq4_{seed}']]


def select_tokens(data):
    """Return owned windows and position/hash provenance; reject insufficient text."""
    arrays, blocks = {}, {}
    for split in ('train', 'validation', 'test'):
        ids = np.asarray(data[split])
        if ids.ndim != 1 or ids.dtype.kind not in 'iu' or np.any(ids < 0):
            raise ValueError(f'invalid {split} token vector')
        if split == 'train':
            available = np.arange(4, len(ids)//512)
            if len(available) < 128:
                raise ValueError('too few unseen train blocks')
            for seed in SEEDS:
                chosen = np.sort(np.random.Generator(np.random.PCG64(seed)).choice(
                    available, 128, replace=False))
                blocks[str(seed)] = chosen.tolist()
                positions = chosen[:, None]*512 + np.arange(512)
                arrays[f'calibration_{seed}'] = ids[positions].astype(np.int64)
        else:
            first = 8 if split == 'validation' else 16
            end = first+64
            if len(ids) < end*513:
                raise ValueError(f'too few unseen {split} windows')
            arrays[split] = ids[first*513:end*513].astype(np.int64).reshape(64, 513)
    return arrays, dict(calibration_blocks=blocks,
        evaluation_window_ids=dict(validation=list(range(8, 72)), test=list(range(16, 80))),
        overlapping_blocks={f'{a}:{b}': sorted(set(blocks[str(a)]) & set(blocks[str(b)]))
                            for a, b in combinations(SEEDS, 2)},
        token_sha256={name: token_hash(ids) for name, ids in arrays.items()})
