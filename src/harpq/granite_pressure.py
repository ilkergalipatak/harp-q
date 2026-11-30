"""Pre-registered envelopes and bidirectional development-panel test for Granite Q4."""
import numpy as np
from .granite_progressive import quality_delta


def envelope(period, payload):
    if period not in range(4) or payload <= 0:
        raise ValueError("invalid period or tensor payload")
    tight = period in (1,2)
    host, gpu = (384,320) if tight else (6144,640)
    if tight and payload <= (host + gpu) << 20:
        raise ValueError("weights do not exceed both limits combined")
    return host, gpu


def admission_outcome(rc, kills, worker):
    if rc==-9 and kills==1 and worker is None:return "host_oom"
    if rc==0 and kills==0 and worker=="torch_cuda_oom":return "device_oom"
    if rc==0 and kills==0 and worker=="completed":return "completed"
    raise ValueError("no independent admission evidence")


def unit_oom(cold, fields):
    expected=dict(Id=cold["group"],Result="oom-kill",LoadState="loaded",ActiveState="failed",
                  MemoryMax=str(cold["host"]<<20),MemorySwapMax="0",OOMPolicy="stop")
    return all(fields.get(k)==v for k,v in expected.items()) and 0<int(fields["MemoryPeak"])<=cold["host"]<<20


def verify_q6_types(types):
    # 24 layers: Q/K/V/O + three merged expert matrices; one tied embedding.
    if dict(types)!={"Q6_K":169,"F32":73}:
        raise ValueError("not the Granite Q6_K inventory")


def position_excess(candidate,harp):
    a,b=(np.asarray(x,dtype=np.float64) for x in (candidate,harp))
    if a.shape!=(64,64) or a.shape!=b.shape or not np.isfinite([a,b]).all():
        raise ValueError("expected complete paired 64-window panel")
    delta=a-b
    def group(x):return dict(targets=x.size,total_nats=float(x.sum()),mean_nats=float(x.mean()))
    first,rest=group(delta[:,0]),group(delta[:,1:]);total=first["total_nats"]+rest["total_nats"]
    return dict(first=first,rest=rest,total_nats=total,first_fraction=first["total_nats"]/total if total else None)


def compare_panel(native, harp, candidate, label="q4"):
    if label not in ("q4","q6","q8"):raise ValueError("unregistered comparator")
    forward = quality_delta(candidate, harp, 64)
    reverse = quality_delta(harp, candidate, 64)
    return {"ppl":{k:float(np.exp(np.mean(a, dtype=np.float64))) for k,a in
                   (("native",native),("harp",harp),(label,candidate))},
            label+"_vs_native":quality_delta(candidate,native,64),label+"_vs_harp":forward,
            "harp_vs_"+label:reverse,"equivalent":forward["pass_1pct"] and reverse["pass_1pct"]}


def q8_gate(panels):
    if set(panels)!={"A0","A8","B0","B8"}:raise ValueError("incomplete external comparison")
    cells={k:compare_panel(*v,"q8") for k,v in panels.items()}
    return dict(cells=cells,equivalent=all(v["equivalent"] for v in cells.values()),distinct_targets=8192)


def inspect_log(log, mib):
    """Pair every post-forward sample with its preceding cumulative counters."""
    def entries(k):
        return [list(map(int,s.split()[1:])) for s in log.splitlines() if s.startswith(k+" ")]
    cap=mib<<20
    if entries("GXPROBE")!=[[cap,cap//8*5,2]]:
        raise ValueError("bad allocator probe")
    reports=entries("GXBUDGET")
    if len(reports)!=1:raise ValueError("missing cap")
    limit,peak,runtime,vmm,managed,denied=reports[0]
    if limit!=cap or not 0<peak<=cap or peak>runtime+vmm or managed or denied:
        raise ValueError("invalid model charge")
    rows=entries("GXPRESS")
    order=[(-2,-1,-1),(-2,-1,0)]+[(r,q,s) for r in range(-1,4)
            for q in ((1,0) if r%2 else (0,1)) for s in range(7)]
    if [tuple(row[:3]) for row in rows]!=order or any(len(r)!=11 for r in rows):
        raise ValueError("invalid clock coverage or order")
    if entries("GXCLOCK")!=[r[:4] for r in rows if r[0]>=0]:
        raise ValueError("independent clock rows differ")
    ns=np.zeros((4,2,7),dtype="i8");rd=ns.copy();fault=ns.copy()
    for prev,row in zip(rows,rows[1:]):
        rep,q,s,t,elapsed,reads,maj,file,anon,refault,cgmaj=row
        if (elapsed<=prev[4] or any(row[k]<prev[k] for k in (5,6,9,10)) or min(file,anon)<0 or
                (rep>=-1 and t<=0)):raise ValueError("bad observation")
        if rep>=0:ns[rep,q,s],rd[rep,q,s],fault[rep,q,s]=t,reads-prev[5],maj-prev[6]
    return dict(peak=peak,model_ready_ns=rows[1][4],first_forward_ready_ns=rows[2][4],
                first_forward_read_bytes=rows[2][5]-rows[1][5],load_read_bytes=rows[1][5]-rows[0][5],
                file_peak_sampled=max(r[7] for r in rows),anon_peak_sampled=max(r[8] for r in rows),
                refault_delta=rows[-1][9]-rows[0][9],majfault_delta=rows[-1][6]-rows[0][6],
                ns=ns.tolist(),read_bytes=rd.tolist(),major_faults=fault.tolist())
