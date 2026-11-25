"""Cold aligned-byte admission for one Mixtral top-2 dispatch of up to eight rows."""
import math

from .chunk_codec import plan_chunks
from .routed_experts import expected_calls


def expert_stage_bytes(hidden,intermediate):
    """No weight file access: one v2 stage of w1, w3 and w2 at export geometry."""
    return sum(c.physical_bytes for shape in ((intermediate,hidden),(intermediate,hidden),
                                              (hidden,intermediate)) for c in plan_chunks(shape).chunks())


def plan_experts(routes,weights,stage_bytes,budget_bytes,policy):
    """Return a complete executable prefix for each actually selected expert, never an idle one.

    Each additional prefix costs the same in this zero-cache, <=8-row dispatch.
    The gate heuristic uses squared, Q15-normalized routing weights and decreasing
    gains (4, 2, 1). This is a proxy for distortion, not a calibrated quality estimate.
    """
    if (not 1<=len(routes)<=8 or len(routes)!=len(weights) or type(stage_bytes) is not int
            or stage_bytes<=0 or stage_bytes%4096 or type(budget_bytes) is not int or budget_bytes<0
            or policy not in ('gate','round-robin')):
        raise ValueError('invalid routed budget or geometry')
    expected_calls(routes)  # validates IDs and distinct top-2 per row
    mass={}
    for pair,w in zip(routes,weights,strict=True):
        if (len(w)!=2 or any(type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=1 for x in w)
                or abs(sum(w)-1)>1e-6):
            raise ValueError('expected two normalized router probabilities')
        for e,x in zip(pair,w,strict=True):
            mass[e]=mass.get(e,0)+round(x*32768)**2
    prefixes=dict.fromkeys(sorted(mass),1)
    slots=budget_bytes//stage_bytes
    if slots<len(prefixes):raise ValueError('mandatory expert bases exceed read budget')
    for _ in range(min(slots,4*len(prefixes))-len(prefixes)):
        active=(e for e in prefixes if prefixes[e]<4)
        if policy=='round-robin':
            e=min(active,key=lambda e:(prefixes[e],e))
        else:
            e=max(active,key=lambda e:(mass[e]*(4,2,1)[prefixes[e]-1],-e))
        prefixes[e]+=1
    return prefixes
