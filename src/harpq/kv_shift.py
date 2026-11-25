"""Fixed 8-group Mistral experiment: move only the third precision stage of K/V weights."""
from .mistral_spec import names

MATRICES=frozenset(names(True)[0])


def check(arm,group):
    if arm not in ('uniform','shift') or type(group) is not int or not 0<=group<8:
        raise ValueError('expected frozen arm and one of eight prompt groups')


def prefix(arm,name,group):
    check(arm,group)
    if name not in MATRICES:raise ValueError('unknown projection')
    if arm=='shift' and name.endswith(('.k_proj','.v_proj')):return 2 if group==7 else 3
    return 2 if group==0 else 3


def allowance(arm,group,quotes,stage_bytes,limit):
    check(arm,group)
    if (len(quotes)<3 or any(type(v) is not int or v<0 for v in quotes) or
            type(stage_bytes) is not int or not 0<stage_bytes<=quotes[2]-quotes[1] or
            type(limit) is not int or limit<0):
        raise ValueError('missing third stage or invalid byte quotation')
    adjustment=stage_bytes*((group==0)-(group==7)) if arm=='shift' else 0
    cost=quotes[1 if group==0 else 2]+adjustment
    if not 0<=cost<=limit:raise ValueError('mixed prefix exceeds the per-forward allowance')
    return cost


def starts(length,excluded):
    if length not in (334660,2811494):raise ValueError('wrong tokenized corpus size')
    result=[(16*i+11)*length//512-32 for i in range(32)]
    if any(s<t+129 and t<s+65 for s in result for t in excluded):
        raise ValueError('overlap with a previous Mistral window')
    return result
