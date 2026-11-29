"""E6-only depth policy and paired, order-insensitive router accounting."""
from collections import Counter
from .checkpoint_block import expert_names
from .mixtral_e6_holdout import transitions


def expert_depths(upgrade):
    return {n: 2 + int(upgrade and e == 6) for e in range(8) for n in expert_names(e)}


def recovery(gold, base, oracle, observed):
    t = transitions(gold, base, observed)
    teacher = transitions(gold, base, oracle)
    net, oracle_net = t['fixed']-t['broken'], teacher['fixed']-teacher['broken']
    kept = sum(set(b) != set(g) and set(g) == set(o) == set(x)
               for g,b,o,x in zip(gold,base,oracle,observed,strict=True))
    return dict(**t, net=net, oracle_net=oracle_net, oracle_fixed=teacher['fixed'],
                oracle_fixes_kept=kept, net_retained=net/oracle_net if oracle_net else None)


def trace_lanes(lines, by_extent, expected):
    """Count actual successful direct-read submissions within delimited rollout passes only."""
    expected=list(expected)
    lane=None; lanes={}
    for line in lines:
        words=line.split()
        if not words: continue
        if words[0]=='E6_BEGIN':
            key=tuple(words[1:])
            if lane or len(lanes)>=len(expected) or key!=expected[len(lanes)]:
                raise ValueError('unexpected or nested measurement')
            lane=key; lanes[key]=Counter()
        elif words[0]=='E6_END':
            if lane!=tuple(words[1:]):
                raise ValueError('unpaired measurement')
            lane=None
        elif lane and words[0].startswith('harpq_'):
            extent=(words[0],*map(int,words[1:]))
            if extent not in by_extent:
                raise ValueError('unknown submitted read')
            lanes[lane][by_extent[extent]]+=1
    if lane or list(lanes)!=expected:
        raise ValueError('incomplete measurement')
    return lanes
