"""One-based crossings of two process-relative consumer arrival curves."""
from math import isfinite


def crossover(packet, control):
    for seq in (packet, control):
        if (not len(seq) or any(not isfinite(x) or x<=0 for x in seq)
                or any(a>=b for a,b in zip(seq,seq[1:]))):
            raise ValueError("expected strictly increasing, positive consumer arrivals")
    wins=[a<b for a,b in zip(packet,control)]
    first=next((i for i,w in enumerate(wins,1) if w),None)
    last_loss=max((i for i,w in enumerate(wins,1) if not w),default=0)
    return first,last_loss+1 if last_loss<len(wins) else None,len(wins)
