"""Paired, unpooled resource admission for the warm RoPE substitution."""


def qualifies(base,table):
    if len(base)!=2 or len(table)!=2 or any(peak<=0 or high<0 for peak,high in [*base,*table]):
        raise ValueError('missing or invalid fresh control/candidate scope')
    return all(not high and peak<control for (control,_),(peak,high) in zip(base,table,strict=True))
