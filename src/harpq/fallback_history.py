"""Registered physical plan, authenticated compact leaf scope, exact sparse read ranges."""
from itertools import groupby
import re

def leaf_size(path):
    size=path.stat().st_size
    if size!=12288+224*65536:raise ValueError('incomplete or oversized MBL1')
    return size

def depth(n):
    m=re.fullmatch(r'model\.layers\.(\d+)\.(mlp\.(?:up|gate|down)_proj|self_attn\.[qkvo]_proj)',n)
    if not m or not 0<=int(m[1])<32:raise ValueError('not a Mistral projection')
    if m[2]=='mlp.down_proj':return 3 if int(m[1]) in (1,24,29,30) else 2
    if m[2]=='mlp.up_proj':return 2
    return 3 if m[2]=='mlp.gate_proj' else 4


def extents(ids):
    if len(ids)!=112 or len(set(ids))!=112 or any(type(i)!=int or not 0<=i<224 for i in ids):
        raise ValueError('need exactly 112 distinct physical down leaves')
    out=[(0,12288)]
    for _,run in groupby(enumerate(sorted(ids)),lambda kv:kv[1]-kv[0]):
        bands=[b for _,b in run];out.append((12288+65536*bands[0],65536*len(bands)))
    return out
