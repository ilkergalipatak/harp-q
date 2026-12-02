"""Summarize all seven preregistered replication pairs; pilot reported separately."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import numpy as np
from audit_granite_gap import audit
from run_granite_gap import panel
from harpq.granite_rtn_wire import projection_bill


def case_summary(case,prompt):
    f,m=case["free"],case["same_inputs"]
    bill=np.asarray(f["delta_expert_file_h2d"])
    return dict(prompt=prompt,branched_at=f["first_consumed_diff"],
                first_prediction_diff=next(iter(f["changed_predictions"]),None),
                free_restored_rows=f["changed_scores"][19:].count(0),
                matched_restored_rows=m["changed_scores"][19:].count(0),
                matched_last_row_exact=m["changed_scores"][-1]==0,
                matched_restored_order_only=sum(r["order_only"] for r in m["routes"][19:]),
                matched_restored_membership=sum(r["membership"] for r in m["routes"][19:]),
                free_gap_bytes=bill[17:19].sum(axis=0).tolist(),
                free_request_bytes=bill.sum(axis=0).tolist())


def distribution(values):
    return dict(min=min(values),median=median(values),max=max(values),
                lower=sum(v<0 for v in values),unchanged=values.count(0),higher=sum(v>0 for v in values))


def traffic_bridge(tier_delta,measured):
    disk,gpu,ram=map(int,tier_delta)
    if disk+gpu+ram:
        raise ValueError("number of routed calls changed")
    base,upper=[np.sum([projection_bill(p,k) for p in ("input","output")],axis=0) for k in (3,4)]
    # Every call uses a W6 parent. Only disk misses read it; both disk and RAM upload it.
    predicted=base*np.array([disk,disk+ram])-4*(upper-base)
    if predicted.tolist()!=list(measured):
        raise ValueError("physical transfer totals do not close against tier counts")
    return dict(disk_parent_delta=disk,h2d_parent_delta=disk+ram)


def tier_counts(path):
    prior=np.loadtxt(path,dtype="i1",usecols=(7,)).reshape(2,32,24,2,8)
    if not np.array_equal(prior[:,:,:,0],prior[:,:,:,1]):
        raise ValueError("inconsistent pair of projections")
    return np.stack([np.bincount(q.ravel(),minlength=3) for q in prior[:,:,:,0]])


def summarize(study,old,slots,exe):
    results={};pins={};intervals=[];scopes=set();boots=set()
    for i in range(8):
        d=study/f"pair{i}" if i else study
        r=audit(d,old,slots,exe,i)
        raw=(json.dumps(r,sort_keys=True,allow_nan=False)+"\n").encode()
        if raw!=(d/"result.json").read_bytes():
            raise ValueError(f"pair {i} replay differs")
        pins[str(i)]=sha256(raw).hexdigest()
        wave,start,_,_=panel(i)
        original=tier_counts(d/"intact/io.txt")
        for arm,workers in r["comparisons"].items():
            tiers=tier_counts(d/arm/"io.txt")-original
            for j,case in enumerate(workers):
                row=case_summary(case,8*wave+start-2+j)
                row.update(traffic_bridge(tiers[j],row["free_request_bytes"]))
                results.setdefault(arm,[]).append(row)
        for arm in r["workers"]:
            rec=json.loads((d/arm/"period.json").read_bytes())
            adm=json.loads((d/(arm+"-admission.json")).read_bytes())
            if rec["group"] in scopes:
                raise ValueError("reused GPU scope")
            scopes.add(rec["group"]);boots.add(adm["boot"]);intervals.append(rec["interval_ns"])
    times=sorted(intervals)
    if len(boots)!=1 or any(x[1]>y[0] for x,y in zip(times,times[1:])):
        raise ValueError("boot changed or GPU intervals overlap")
    stats={}
    for arm,all_rows in results.items():
        if [x["prompt"] for x in all_rows]!=list(range(16)):
            raise ValueError("incomplete prompt coverage")
        rows=all_rows[2:]
        stats[arm]=dict(prompts=len(rows),changed_prediction=sum(r["first_prediction_diff"] is not None for r in rows),
                        branched_inputs=sum(r["branched_at"] is not None for r in rows),
                        matched_fully_restored=sum(r["matched_restored_rows"]==13 for r in rows),
                        free_fully_restored=sum(r["free_restored_rows"]==13 for r in rows),
                        matched_last_exact=sum(r["matched_last_row_exact"] for r in rows),
                        matched_order_only=sum(r["matched_restored_order_only"] for r in rows),
                        matched_membership=sum(r["matched_restored_membership"] for r in rows),
                        disk_parent=distribution([r["disk_parent_delta"] for r in rows]),
                        h2d_parent=distribution([r["h2d_parent_delta"] for r in rows]),
                        file=distribution([r["free_request_bytes"][0] for r in rows]),
                        h2d=distribution([r["free_request_bytes"][1] for r in rows]))
    return dict(pair_sha256=pins,workers=len(scopes),pilot_prompts=[0,1],
                replication_stats=stats,all_prompts=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("study","old","slots"):p.add_argument(key,type=Path)
    p.add_argument("exe_sha");a=p.parse_args()
    print(json.dumps(summarize(a.study,a.old,a.slots,a.exe_sha),sort_keys=True,allow_nan=False))
