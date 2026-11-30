"""Fixed-placement metadata and four-period native decode comparison."""
import numpy as np


def slot_map(order,enabled,*,width=2):
    if type(width)!=int or width not in (1,2):raise ValueError("unsupported native cache width")
    ranks=np.asarray(order)
    if (ranks.shape!=(24,32) or not np.issubdtype(ranks.dtype,np.integer) or
            not np.all(np.sort(ranks,axis=1)==np.arange(32))):
        raise ValueError("expected all 32 experts in each layer")
    table=np.zeros((24,32),np.uint8)
    if enabled:
        np.put_along_axis(table,ranks[:,:width],1,axis=1)
        np.put_along_axis(table,ranks[:,width:3*width],2,axis=1)
    return table.tobytes()


def clock_gate(ns):
    ns=np.asarray(ns)
    if ns.shape!=(4,4,2,7) or not np.issubdtype(ns.dtype,np.integer) or ns.min()<=0:
        raise ValueError("incomplete four-period timing")
    results=[]
    for q in range(2):
        row={}
        for arm,idx in (("zero",[0,3]),("frequency2",[1,2])):
            x=ns[idx,:,q,4:]/1e6
            row[arm]=dict(mean_ms=float(x.mean()),p95_ms=float(np.quantile(x,.95)),
                          period_mean_ms=x.mean(axis=(1,2)).tolist())
        a,b=row["frequency2"],row["zero"]
        row.update(n=24,**{"pass":all(a[k]<=.90*b[k] for k in ("mean_ms","p95_ms")) and
                          max(a["period_mean_ms"])<min(b["period_mean_ms"])})
        results.append(row)
    return results
