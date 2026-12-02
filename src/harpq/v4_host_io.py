"""Independent working set of the deployed coarse V4 two-pass purchase policy."""
from .channel_bands import LEAF


def offsets(up_rank, down_rank):
    if any(len(rank)!=112 or any(type(k)!=int for k in rank) or sorted(rank)!=list(range(112))
           for rank in (up_rank,down_rank)):
        raise ValueError('expected full physical permutations')
    deep=set(down_rank[:12])
    result=[[4*k*LEAF,LEAF,LEAF,True] for k in sorted(up_rank[:20])]
    for k in sorted(down_rank[:60]):
        length=(1+(k in deep))*LEAF
        result.append([(4*k+1)*LEAF,length,length,True])
    return result
