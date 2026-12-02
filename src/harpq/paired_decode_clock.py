"""Aggregate the preregistered matched-history, zero-slot Mistral timing pilot."""
import numpy as np


def check_generation(run, arm, *, warm):
    steps = run["steps"]
    if (arm not in ("harp","static") or not 1<=len(steps)<=9 or type(run["eos"])!=bool
            or (len(steps)<9 and not run["eos"]) or not 0<=run["max_error"]<0.004):
        raise ValueError("self-fed completion or full-history comparison failed")
    expected = (1568 if arm=="static" else 1596)<<20
    for j, s in enumerate(steps):
        if (s["step"]!=j or s["ns"]<=0 or s["kv"]!=262144*(16+j)
                or s["price"]!=expected or (not warm and s["guest"]!=expected)):
            raise ValueError("invalid self-fed step receipt")


def summarize(rows):
    expected = [(r,a) for r in range(4) for a in
                (("static","harp") if r%2==0 else ("harp","static"))]
    if [(d["row"],d["arm"]) for d in rows] != expected:
        raise ValueError("incomplete or unordered AB/BA requests")
    scopes = {r["scope"] for r in rows}
    if len(scopes)!=1 or not next(iter(scopes)).startswith("run-"):
        raise ValueError("requests did not share their admitted scope")
    times = {a:[] for a in ("static","harp")}
    for r in rows:
        arm = r["arm"]
        if (r["warm"] is not False or r["common"]!=13934542848
                or not r["common"]<=r["peak"]<=16<<30 or len(r["steps"])!=9):
            raise ValueError("wrong residency or measurement envelope")
        ns = []
        for j,s in enumerate(r["steps"]):
            errors = np.array([s["lz_err"],s["target_err"]])
            price = (1568 if arm=="static" else 1596)<<20
            if (s["step"]!=j or s["guest"]!=price or s["payload"]!=price
                    or s["kv"]!=262144*(16+j) or type(s["ns"]) is not int or s["ns"]<=0
                    or not np.isfinite(errors).all() or errors.min()<0 or errors.max()>=0.004):
                raise ValueError("invalid step, disk receipt, numerical result, or GPU KV")
            ns.append(s["ns"])
        times[arm].append(ns)
    results = {}
    for arm, ns in times.items():
        ms=np.asarray(ns,dtype=np.float64)*1e-6
        results[arm] = {"ttft_median_ms":float(np.median(ms[:,0])),
                        "decode_median_ms":float(np.median(ms[:,1:])),
                        "decode_p95_ms":float(np.quantile(ms[:,1:],.95))}
    results["harp_relative_pct"] = {k:100*(v/results["static"][k]-1)
                                    for k,v in results["harp"].items()}
    return results
