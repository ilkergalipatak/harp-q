"""Audit an exploratory byte-priced ceiling against the independent 128-row study."""
import argparse
import json
from pathlib import Path
import numpy as np
from audit_qgroup import audit as primary
from q_gate_stripes import GPU
from harpq.lazy_experts import bound_bytes
from harpq.qgroup import PINS, page_budget
from harpq.mixtral_wsl import verify_admission


def audit(root,pins,receipts):
    main=primary(root,pins);scores={}
    static_pin=None
    widths=(1,2,4,8,16,32,64,128)
    for k,pin in zip(("fit","wiki","play"),receipts,strict=True):
        panel=root/("page-"+k)
        rec=json.loads(bound_bytes(panel/"result.json",pin,32768))
        if (rec["layout"]!=main["layout"] or rec["gpu"]!=GPU or rec["panel"]!=PINS[k] or
                rec["arm"]!=k or rec["sparse_reads"] is not False):
            raise ValueError("wrong ceiling experiment")
        verify_admission(GPU,rec["idle"])
        if k=="fit":
            static_pin=rec["static"]
            fit=json.loads(bound_bytes(panel/"static.json",static_pin,65536))
            if fit["layout"]!=main["layout"] or fit["panel"]!=PINS["fit"]:
                raise ValueError("wrong calibration source")
            for w in widths:
                idx=fit["static"][str(w)]
                if len(set(idx))!=len(idx) or len(idx)!=page_budget(w)[1] or min(idx)<0 or max(idx)>=14336//w:
                    raise ValueError("wrong static subframe budget")
            continue
        if rec["static"]!=static_pin:raise ValueError("different static plan")
        raw=json.loads(bound_bytes(panel/"windows.json",rec["windows"],1<<20))
        sizes={}
        prior=None
        for w in widths:
            f,count=page_budget(w)
            rows=np.array(raw[str(w)])
            if (rows.shape!=(64,4) or not np.isfinite(rows).all() or np.any(rows<0)
                    or np.any(rows[:,0]<=0) or (prior is not None and not np.array_equal(prior,rows[:,0]))
                    or np.any(rows[:,1:3]>rows[:,3:4]*(1+1e-12)) or np.any(rows[:,3]>rows[:,0]*(1+1e-12))):
                raise ValueError("invalid oracle ledger")
            prior=rows[:,0];tot,ca,st,hi=rows.sum(0)
            sizes[str(w)]=dict(read_bytes=f*count,packets=count,causal=ca/tot,static=st/tot,oracle=hi/tot)
        for n in ("causal","static","oracle"):
            if abs(main["results"][k]["hidden"][n]-sizes["128"][n])>1e-10:
                raise ValueError("128-row experiment did not replicate")
        scores[k]=sizes
    return dict(pages=scores,layout=main["layout"],static=static_pin)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    p.add_argument("pins",nargs=3);p.add_argument("receipts",nargs=3)
    a=p.parse_args()
    print(json.dumps(audit(a.root,a.pins,a.receipts),sort_keys=True,allow_nan=False))
