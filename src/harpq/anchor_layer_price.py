"""Frozen selection independent of tensor contents and compressed sizes."""
from collections import Counter


def select_layers(table):
    rows=[table.get(f'blk.{i}.ffn_down.weight') for i in range(32)]
    if any(not isinstance(r,list) or len(r)!=5 for r in rows):raise ValueError('incomplete down-projection inventory')
    pool=[i for i,r in enumerate(rows) if i!=16 and r[1:]==['|u1',[4096,8064],'Q4_K',[4096,14336]]]
    if len(pool)<3:raise ValueError('insufficient eligible matrices')
    return (pool[0],pool[(len(pool)-1)//2],pool[-1]),dict(Counter(r[3] for r in rows))
