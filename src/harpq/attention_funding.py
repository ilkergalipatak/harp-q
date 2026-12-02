"""Fixed experimental attention/FFN trades; stage counts refer to real files."""
GROUPS={'w8-8':8,'w6-8':8,'w8-23':23,'w6-23':23,'qo-21':21,'w6-full':112,'w8-full':112}


def group_count(arm):
    if arm not in GROUPS:raise ValueError('unknown attention trade')
    return GROUPS[arm]


def attention_depth(arm,name):
    group_count(arm);role=name.rsplit('.',1)[-1]
    if '.self_attn.' not in name or role not in ('q_proj','k_proj','v_proj','o_proj'):raise ValueError('not an attention weight')
    return 3 if arm.startswith('w6') or arm.startswith('qo') and role in ('q_proj','o_proj') else 4
