"""Second, nonresident-base budget: matched physical study only."""
def admission_periods():
    return ((2,0),(4,0),(4,1),(2,1))

def admission_limits(host_gib):
    from .qresident import capacity
    if type(host_gib) is not int or host_gib not in (2,4):raise ValueError("unregistered host envelope")
    gpu,ram,cap=capacity("small","row")
    return gpu,(384<<20 if host_gib==2 else ram),cap

def attempt_status(rc,events):
    if rc!=0 and events["oom_kill"]>0:return "oom"
    return "finished" if rc==0 and events["oom"]==events["oom_kill"]==0 else "failed"

def verify_scope(start,end,gib,previous,seen):
    if (not start["scope"].startswith("run-") or start["scope"] in seen or
            not 0<=previous<=start["begin"]<end["end"] or
            any(start[k]!=end[k] for k in ("scope","begin","cap","swap")) or
            end["cap"]!=gib<<30 or end["swap"]!=0 or end["peak"]<=0 or
            start["events"]["oom"] or start["events"]["oom_kill"] or
            end["status"]!=attempt_status(end["rc"],end["events"])):
        raise ValueError("wrong, reused, overlapping or incomplete scope")
    return end["status"]

def jobs():
    arms=("scan-now","single-exact","eight-exact")
    return [(f"smallband-{rep}-{arm}","small","scan",rep,"row")
            for rep,order in enumerate((arms,arms[::-1])) for arm in order]


def warm_traffic(step):
    base,up,row,hits=(step[k] for k in ("base","pages","embedding","sources"))
    if (len(base)!=2 or len(up)!=3 or row!=[8192,8192] or min(*base,*up)<=0 or
            set(hits)!={"gpu","ram","disk"} or sum(hits.values())!=224 or min(hits.values())<1):
        raise ValueError("not the warm three-tier small-budget workload")
    return tuple(sum(v[i] for v in (base,up,row)) for i in (0,1))


def spill_floor(mandatory_payload,gpu_slots,ram_slots):
    """One dense token, fixed prefixes, no retention outside the two weight pools."""
    if any(type(x)!=int or x<0 for x in (mandatory_payload,gpu_slots,ram_slots)):
        raise ValueError("nonnegative byte counts required")
    return max(0,mandatory_payload-gpu_slots-ram_slots)
