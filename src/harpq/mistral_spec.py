"""Pinned identities and coverage for the Mistral-7B-v0.1 pilot."""
REVISION='27d67f1b5f57dc0953326b2601d68371d40ea8da'
PROMPT_IDS=(1,415,7212,349)  # Local tokenizer for "The sky is", including BOS.
TOKENIZER_FILES={'special_tokens_map.json':'451134b2ddc2e78555d1e857518c54b4bdc2e87d',
                 'tokenizer.json':'1e9f59c515a01088e1f7f72b68ab99f92d15fb96',
                 'tokenizer.model':'dadfd56d766715c61d2ef780a525ab43b8e6da4de6865bda3d95fdef5e134055',
                 'tokenizer_config.json':'c482ae9f11e5008531fa78cf5d85fee7f5056bb6'}
SHARDS={
    'model-00001-of-00002.safetensors':(9942981696,'9742cb4764964155b7a5f35eefad651f590006091ddeb536863d6c5865cca1b9'),
    'model-00002-of-00002.safetensors':(4540516344,'9bcf56354ec0c68b5f8e97b4f3b02d16af899a65b0868d6dba5a51c1b30f01cb')}
PROJECTIONS=('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj',
             'mlp.gate_proj','mlp.up_proj','mlp.down_proj')


def names(full):
    layers=range(32 if full else 1)
    return ({f'model.layers.{i}.{s}' for i in layers for s in PROJECTIONS},
            {f'model.layers.{i}.{s}.weight' for i in layers
             for s in ('input_layernorm','post_attention_layernorm')}
            | ({'model.embed_tokens.weight','model.norm.weight','lm_head.weight'} if full else set()))


def check_layer_gate(value):
    expected=dict(passed=True,prefixes=[1,2,3,4],elements=4096,allclose=[True]*4,calls=[7]*4,finite=[True]*4)
    if any(value.get(k)!=v for k,v in expected.items()): raise ValueError('layer 0 parity gate has not passed')
