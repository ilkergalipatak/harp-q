"""Frozen sampling unit and period order for the Granite follow-up clock."""
from .granite_live_ready import clock_job

EXE={"tight":"73cb607b1a1c06b06f26f1b91a7a7c4a351df91ed3aaa728157784e3ed5bf122",
     "wide":"ffb50784f3ca63c4ef43c2b1d0d0cf9d59b1bee7196e754dc6b90440f81dbbcd"}

def pair_view(prompts,h):
    if type(h)!=int or h not in range(1,8) or len(prompts)!=16:raise ValueError("wrong replication pair/panel")
    return prompts[2*h:2*h+2],h//4,2+2*(h%4)

def jobs(clock):
    for i in (range(4) if clock else [None]):
        for h in (range(7,0,-1) if i in (1,3) else range(1,8)):
            for b in (("wide","tight") if (h+(i or 0))%2 else ("tight","wide")):
                arm,rev=clock_job(b,i) if clock else ("paired",False)
                yield h,b,i,arm,rev

def tag(h,arm,i):
    return (f"h{h}-" if h else "")+(arm if i is None else f"p{i}-{arm}")

def summarize(cells):
    import numpy as np
    arms=("serial","paired");pairs=range(1,8)
    if set(cells)!={(h,a,r) for h in pairs for a in arms for r in (False,True)}:
        raise ValueError("incomplete seven-pair clock")
    times=np.empty((7,2,2),dtype="i8");counts=np.empty_like(times);details={};joint_bytes=True
    for h in pairs:
        for j,a in enumerate(arms):
            for k in range(2):
                row=cells[h,a,bool(k)]
                times[h-1,j,k]=row["timing"]["makespan_ns"];counts[h-1,j,k]=sum(row["emitted"])
                canonical=cells[h,"serial",False]["emitted"]
                if row["emitted"]!=(canonical[::-1] if k else canonical):raise ValueError("changed lane length")
        t=times[h-1];n=counts[h-1]
        if np.any(n<2) or np.any(t<=0):raise ValueError("invalid count or interval")
        ratios=t[0]/t[1]
        bills=[np.asarray([cells[h,a,k]["reads_file_h2d_guest"][1:3] for k in (False,True)]) for a in arms]
        if any(not np.array_equal(x[0],x[1]) for x in bills):raise ValueError("order-dependent pair bill")
        joint_bytes=joint_bytes and bool(np.all(bills[1][0]<bills[0][0]))
        details[str(h)]=dict(ratio=float(t[0].sum()/t[1].sum()),by_order=ratios.tolist(),
                             file_h2d=[x[0].tolist() for x in bills],tokens_one_order=int(n[0,0]))
    # Same emitted IDs within each cluster for both arms, so token totals
    # cancel in each paired bootstrap ratio, even with early EOS.
    totals=times.sum(axis=2)
    draw=np.random.default_rng(620432).integers(0,7,size=(5000,7))
    resampled=totals[draw].sum(axis=1)
    lower=float(np.quantile(resampled[:,0]/resampled[:,1],.05))
    wins=int((totals[:,0]>totals[:,1]).sum());ratio=float(totals[:,0].sum()/totals[:,1].sum())
    metrics={}
    for j,a in enumerate(arms):
        obs=[cells[h,a,k] for h in pairs for k in (False,True)]
        times_ns=[r["timing"] for r in obs]
        intervals=[n for r in times_ns for lane in r["itl_ns"] for n in lane]
        def lane_mean(field):return (np.mean([r[field] for r in times_ns],axis=0)/1e9).tolist()
        metrics[a]=dict(tokens=int(counts[:,j].sum()),token_s=float(counts[:,j].sum()*1e9/totals[:,j].sum()),
             mean_ttft_by_lane_s=lane_mean("ttft_ns"),mean_completion_by_lane_s=lane_mean("completion_ns"),
             mean_itl_s=float(np.mean(intervals)/1e9) if intervals else None,
             p95_itl_s=float(np.quantile(intervals,.95)/1e9) if intervals else None,
             reads_file_h2d_guest=np.sum([r["reads_file_h2d_guest"] for r in obs],axis=0).tolist())
    return dict(pairs=details,arms=metrics,throughput_ratio=ratio,lower95=lower,pair_wins=wins,
                wins_both_orders=int(np.all(times[:,0]>times[:,1],axis=1).sum()),
                less_file_and_h2d_every_pair=joint_bytes,passes=wins>=6 and ratio>=1.05 and lower>1 and joint_bytes)
