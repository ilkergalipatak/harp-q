"""Metadata-only gate for the pinned public Mixtral-8x7B-v0.1 checkpoint."""
import re

from .checkpoint_block import TOKEN_IDS

REVISION='fc7ac94680e38d7348cfa806e51218e6273104b0'
INDEX_SHA='a8f30ebfaf569d5cc6358a32009342a3e73d4553a340cc38a6319457d9dc13e6'
CONFIG_SHA='9d56d04b36d0fd12ff54ae4c5bac769cc176e254e64ff71144614b6318b40793'
FIRST='model-00001-of-00019.safetensors'
FIRST_SIZE=4892809584
FIRST_SHA='b43400ce8695edf089a8c276245f670ef0f39e798688e7cf9256636c8f5da053'


def validate_block_source(kind, receipt, config):
    """Keep the reduced control and the official first shard distinct on every evidence path."""
    if kind not in ('pretrained', 'fixture') or receipt.get('kind') != kind:
        raise ValueError('wrong block source kind')
    real = kind == 'pretrained'
    fields = ('num_hidden_layers', 'hidden_size', 'intermediate_size', 'num_attention_heads',
              'num_key_value_heads', 'num_local_experts', 'num_experts_per_tok')
    expected = (32, 4096, 14336, 32, 8, 8, 2) if real else (1, 256, 512, 4, 2, 8, 2)
    if (config.get('model_type') != 'mixtral' or any(type(config.get(k)) is not int for k in fields)
            or tuple(config[k] for k in fields) != expected):
        raise ValueError('wrong block geometry')
    source = (receipt['revision'], receipt['shard_sha256'], receipt['config_sha256'])
    if (receipt.get('tile_checks') != 28 or receipt.get('input_ids') != list(TOKEN_IDS)
            or (real and source != (REVISION, FIRST_SHA, CONFIG_SHA))
            or (not real and (source[0] is not None or source[1] == FIRST_SHA or source[2] == CONFIG_SHA
                or not all(isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v) for v in source[1:])))):
        raise ValueError('wrong block provenance or input sequence')


def block_tensors(i):
    if type(i) is not int or not 0<=i<32:raise ValueError('invalid Mixtral layer')
    parts=['input_layernorm','post_attention_layernorm','block_sparse_moe.gate']
    parts.extend('self_attn.'+p+'_proj' for p in ('q','k','v','o'))
    parts.extend(f'block_sparse_moe.experts.{e}.w{w}' for e in range(8) for w in (1,2,3))
    return {f'model.layers.{i}.{k}.weight' for k in parts}


def block_shards(weight_map,i):
    expected=block_tensors(i)
    if expected!={k for k in weight_map if k.startswith(f'model.layers.{i}.')}:
        raise ValueError('incomplete or unexpected Mixtral block inventory')
    return sorted({weight_map[k] for k in expected})
