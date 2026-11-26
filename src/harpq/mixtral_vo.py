"""Frozen first-block V/O-only policies and independent expected direct reads."""
import numpy as np
from .checkpoint_block import ATTN, checkpoint_calls, expert_names

CLOCK_ORDER = ((2,3,4),(3,4,2),(4,2,3))
EXPERTS = frozenset(n for e in range(8) for n in expert_names(e))
FAST_LIB = '627a6f82342d47d8a79c57533f7432bea17bc8724f495fcb710beb12146b6ec4'


def panel(prompts, old):
    if (prompts.shape != (6,16) or prompts.dtype != np.int64 or old.shape != (16,4)
            or not (0 <= prompts.min() <= prompts.max() < 32000)):
        raise ValueError('expected six pinned test prompts and prior router panel')
    rows = np.stack([prompts[0,12:16],*(r[s:s+4] for r in prompts for s in (0,8))])
    chosen = set(map(tuple,rows))
    if len(chosen) != 13 or chosen.intersection(map(tuple,old)):
        raise ValueError('duplicate or exposed four-token input')
    return rows


def stage(name,p):
    if type(p) is not int or p not in (2,3,4) or (name not in ATTN and name not in EXPERTS):
        raise ValueError('unknown projection or policy')
    return p if name in ATTN[2:] else 2


def packet_plan(p,case,rows,layouts,packets):
    if len(rows) != 4:
        raise ValueError('expected exactly four positions')
    yield ('harpq_vo_case',p,case)
    for pos,routes in ((0,rows[:3]),(3,rows[3:])):
        yield ('harpq_moe_begin',p,pos)
        for n,_ in checkpoint_calls(routes):
            for s in range(stage(n,p)):
                for c in range(layouts[n].chunk_count):
                    yield packets[n,s,c]
        yield ('harpq_moe_end',p,pos)
