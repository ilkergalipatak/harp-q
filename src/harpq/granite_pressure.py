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


def compare_panel(native, harp, q4):
    forward = quality_delta(q4, harp, 64)
    reverse = quality_delta(harp, q4, 64)
    return dict(ppl={k:float(np.exp(np.mean(a, dtype=np.float64))) for k,a in
                     (("native",native),("harp",harp),("q4",q4))},
                q4_vs_native=quality_delta(q4,native,64), q4_vs_harp=forward,
                harp_vs_q4=reverse, equivalent=forward["pass_1pct"] and reverse["pass_1pct"])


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
