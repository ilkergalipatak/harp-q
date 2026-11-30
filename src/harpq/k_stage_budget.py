"""Budget only the uploads reachable in the fully placed, corrected dense decode graph."""
import re


def stage_plan(costs,slots,old_capacity):
    if (not costs or set(costs)!=set(slots) or set(slots.values())-{"ram","gpu"} or
        any(type(v)!=int or v<=0 for v in costs.values()) or
        any(not re.fullmatch(r"blk\.\d+\.(attn_(q|k|v|output)|ffn_(gate|up|down))\.weight",n) for n in slots)):
        raise ValueError("requires fully placed dense projections")
    ram=[n for n in slots if slots[n]=="ram"]
    if not ram or old_capacity!=max(costs[n] for n in ram):raise ValueError("unknown transfer allowance")
    keys=sorted(n for n in ram if ".attn_" in n)
    cap=max((costs[n] for n in keys),default=0)
    remaining=2*(old_capacity-cap);kept=[]
    for n in keys:
        if costs[n]<=remaining:kept.append(n);remaining-=costs[n]
    return cap,tuple(kept)
