"""Metadata-only gate for the pinned public Mixtral-8x7B-v0.1 checkpoint."""
REVISION='fc7ac94680e38d7348cfa806e51218e6273104b0'
INDEX_SHA='a8f30ebfaf569d5cc6358a32009342a3e73d4553a340cc38a6319457d9dc13e6'
CONFIG_SHA='9d56d04b36d0fd12ff54ae4c5bac769cc176e254e64ff71144614b6318b40793'
FIRST='model-00001-of-00019.safetensors'
FIRST_SIZE=4892809584
FIRST_SHA='b43400ce8695edf089a8c276245f670ef0f39e798688e7cf9256636c8f5da053'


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
