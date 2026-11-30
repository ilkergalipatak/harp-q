"""Registered prompt-only comparison; never align logits after generated inputs diverge."""
from io import BytesIO
import numpy as np
from .lazy_experts import bound_bytes
from .micro_teacher import PANELS


def prompt128(ids):
    if ids.shape!=(512,65) or ids.dtype!=np.int64:raise ValueError("not a sealed confirmation panel")
    return ids[128,:16].tolist()


def registered_prompt(path,key):
    return prompt128(np.load(BytesIO(bound_bytes(path,PANELS[key],1<<20)),allow_pickle=False))


def verify_rolling(calls,emissions,weight_bytes):
    if (not 1<=emissions<=16 or weight_bytes<=0 or
            calls!=[[16 if i==0 else 1,16+i,weight_bytes] for i in range(emissions)]):
        raise ValueError("wrong dense prefill, incremental KV context, or pack traffic")
    return emissions*weight_bytes


def aligned(dense,physical,y,x):
    for tokens,scores in ((dense,y),(physical,x)):
        if (not 1<=len(tokens)<=16 or 2 in tokens[:-1] or (len(tokens)<16 and tokens[-1]!=2)
            or scores.ndim!=2 or scores.shape[0]!=15+len(tokens) or scores.shape[1]<2 or
            not np.isfinite(scores).all() or scores[15:].argmax(1).tolist()!=tokens):
            raise ValueError("incomplete stream, output after EOS, or tokens inconsistent with logits")
    if x.shape[1]!=y.shape[1]:raise ValueError("different vocabularies")
    common=next((i for i,(a,b) in enumerate(zip(dense,physical)) if a!=b),min(len(dense),len(physical)))
    diff=None
    if dense!=physical:
        pos=15+common
        top=np.partition(y[pos],-2)[-2:]
        diff=dict(emission_index=common,position=pos,dense=dense[common],physical=physical[common],
                  dense_margin=float(top[1])-float(top[0]))
    return dict(common_emissions=common,compared_positions=15+common+int(diff is not None),
                equal=diff is None,first_difference=diff,same_stop=(dense[-1]==2)==(physical[-1]==2))
