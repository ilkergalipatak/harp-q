"""Secondary paired clock diagnostics for the fixed-horizon Mistral study."""
from statistics import quantiles


def paired(q, e):
    if any(len(clock)!=46 or any(type(ns) is not int or ns<=0 for ns in clock) for clock in (q,e)):
        raise ValueError('expected two matched 46-position clocks in integer nanoseconds')
    def pct(old,new):
        return 100*(new-old)/old
    p95=[quantiles(x,n=100,method='inclusive')[94] for x in (q,e)]
    return dict(wins=sum(b<a for a,b in zip(q,e,strict=True)), mean_pct=pct(sum(q),sum(e)),
                p95_pct=pct(*p95),half_mean_pct=[pct(sum(q[j:j+23]),sum(e[j:j+23])) for j in (0,23)])
