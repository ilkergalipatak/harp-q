"""Frozen C2 selection and identity checks, independent of torch/model execution."""
import json
import re

import numpy as np

from .representation_diagnostic import CONDITIONS
from .w4_protocol import SEEDS, diagnostic_rows, token_hash


def matrix_names():
    return [f'model.layers.{block}.{owner}.{projection}_proj' for block in (0,10,21)
            for owner,projection in [('self_attn','q'),('self_attn','k'),('self_attn','v'),
                                     ('self_attn','o'),('mlp','gate'),('mlp','up'),('mlp','down')]]


def _wire(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _blocks(total, calibration):
    if isinstance(total,bool) or not isinstance(total,int) or total//512 < 132:
        raise ValueError('insufficient full training blocks')
    available = np.arange(4,total//512)
    expected = {str(seed):np.sort(np.random.Generator(np.random.PCG64(seed)).choice(
        available,128,replace=False)).tolist() for seed in SEEDS}
    if _wire(calibration) != _wire(expected):
        raise ValueError('calibration blocks differ from B1 selection')
    excluded = sorted(set(range(4)).union(*map(set,expected.values())))
    remaining = np.setdiff1d(np.arange(total//512), excluded)
    if len(remaining) < 64:
        raise ValueError('fewer than 64 nonoverlapping probe blocks')
    chosen = np.sort(np.random.Generator(np.random.PCG64(20261106)).choice(
        remaining,64,replace=False))
    return chosen,excluded


def _record(total, calibration, identity, probe_hash):
    sizes = dict(source_commit=40, b1_protocol_sha256=64, b1_artifacts_sha256=64,
                 train_sha256=64, model_revision=40, dataset_revision=40)
    if not isinstance(identity,dict) or set(identity) != set(sizes) or any(
            not isinstance(identity[k],str) or not re.fullmatch('[0-9a-f]{%d}' % n,identity[k])
            for k,n in sizes.items()):
        raise ValueError('complete protocol source/asset identities required')
    chosen,excluded = _blocks(total,calibration)
    return dict(schema='harpq-representation-protocol-v1', diagnostic_only=True,
        identity=dict(identity), train_token_count=total, calibration_seed=20261103,
        calibration_blocks={k:list(v) for k,v in calibration.items()}, excluded_blocks=excluded,
        probe_seed=20261106, probe_blocks=chosen.tolist(), probe_token_sha256=probe_hash,
        observed_tokens=32768, sampled_tokens=256, sample_rows=diagnostic_rows(32768).tolist(),
        matrices=matrix_names(), conditions=list(CONDITIONS), prefixes=[1,2],
        fitter=dict(tile_shape=[128,128],group_size=128,starts=2,updates_per_start=8,
                    chunk_groups=512, scale_dtype='float16', decode_dtype='float32',
                    condition_parameters={k:dict(grid=g,base_weight=w) for k,(g,w) in CONDITIONS.items()}),
        teacher=dict(batch=1,context=512,dtype='float16',attention='eager',use_cache=False,tf32=False))


def _tokens(values):
    ids = np.asarray(values)
    if ids.dtype.kind not in 'iu' or not ids.size or np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max):
        raise ValueError('nonnegative int64-compatible token IDs required')
    return ids


def make_protocol(train_tokens, calibration_blocks, identity):
    """Freeze 64 train windows; exclude every B1 calibration block and C1 blocks0–3."""
    ids = _tokens(train_tokens)
    if ids.ndim != 1:
        raise ValueError('one-dimensional training token vector required')
    blocks,_ = _blocks(len(ids),calibration_blocks)
    windows = ids[blocks[:,None]*512+np.arange(512)].astype(np.int64)
    return _record(len(ids),calibration_blocks,identity,token_hash(windows)), windows


def validate_protocol(record, windows):
    """Rebuild the frozen contract; the caller additionally pins its external file hash."""
    ids = _tokens(windows)
    if ids.shape != (64,512):
        raise ValueError('exact64x512 probe coverage required')
    try:
        expected = _record(record['train_token_count'],record['calibration_blocks'],
                           record['identity'],token_hash(ids))
    except (KeyError,TypeError) as error:
        raise ValueError('incomplete C2 protocol') from error
    if _wire(record) != _wire(expected):
        raise ValueError('C2 protocol/coverage/identity mismatch')
