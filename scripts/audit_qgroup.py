"""CPU replay of paired window energies, budget, fit receipt and fresh panel identity."""
import argparse
import json
from pathlib import Path

import numpy as np
from harpq.qgroup import gains, PINS, SEAL
from harpq.lazy_experts import bound_bytes
from harpq.mixtral_wsl import verify_admission
from harpq.anchor_packets import frame_size
from q_gate_stripes import GPU, MANIFEST


def audit(root, pins):
    def read(path,pin):
        return json.loads(bound_bytes(path,pin,1<<20))
    panels=read(root/"panels/seal.json",SEAL)["panels"]
    fitdir=root/"out-fit"
    recs={}
    for k,h in zip(("fit","wiki","play"),pins,strict=True):
        rec=read(root/("out-"+k)/"result.json",h)
        if (rec["arm"]!=k or rec["panel"]!=PINS[k] or panels[k]["file"]!=PINS[k] or
                rec["gpu"]!=GPU or rec["sparse_physical_run"] is not False):
            raise ValueError("wrong worker")
        verify_admission(GPU,rec["idle"])
        recs[k]=rec
    fit=recs["fit"]; layout=read(fitdir/"layout.json",fit["layout"])
    p=np.frombuffer(bound_bytes(fitdir/"order.u16",fit["map"],28672),"<u2")
    if (layout["fit"]!=PINS["fit"] or layout["map"]!=fit["map"] or layout["source"]!=MANIFEST
            or layout["map_bytes"]!=28672 or not np.array_equal(np.sort(p),np.arange(14336))):
        raise ValueError("invalid map")
    for static in ("static","original_static"):
        s=layout[static]
        if len(s)!=28 or len(set(s))!=28 or min(s)<0 or max(s)>=112:
            raise ValueError("wrong static budget")
    ctx=fit["context"]
    if len(set(ctx["projections"]))!=18 or ctx["bytes"]<=0:
        raise ValueError("wrong context receipt")
    result={}
    for k in ("wiki","play"):
        rec=recs[k];raw=read(root/("out-"+k)/"ledger.json",rec["ledger"]); arms=raw["arms"]
        if (rec["context"]!=ctx or rec["layout"]!=fit["layout"] or rec["logical_refinement_bytes"]!=28*frame_size(4096,2)
                or set(arms)!={"static","causal","oracle","original_static","original_causal","original_oracle"}
                or any(np.shape(v)!=(64,4) for v in arms.values())):
            raise ValueError("mismatched scoring run")
        v=gains(arms); channel=np.asarray(raw["channel"])
        if (channel.shape!=(64,2) or not np.isfinite(channel).all() or np.any(channel<0)
                or not np.array_equal(channel[:,0],np.asarray(arms["causal"])[:,0])):
            raise ValueError("unpaired channel ceiling")
        ceiling=channel.sum(0)[1]/channel.sum(0)[0]
        if (v!=rec["grade"] or ceiling!=rec["relaxed_channel_oracle"] or
                ceiling+1e-10<max(v["hidden"].values()) or not 0<=ceiling<=1):
            raise ValueError("scores changed")
        # Descriptive, paired uncertainty; does not change the prespecified gate.
        sel=np.random.default_rng(620354).integers(0,64,size=(10000,64))
        c,s=(np.asarray(arms[n]) for n in ("causal","static"))
        d=(s[:,3]-c[:,3])[sel].sum(1)/c[:,2][sel].sum(1)
        result[k]=dict(**v,channel_ceiling=ceiling,down_gap_interval95=np.quantile(d,[.025,.975]).tolist(),
                       parity=rec["max_abs_parity"],inverse_us=rec["inverse_gather_us"])
    return dict(panels=SEAL,layout=fit["layout"],map=fit["map"],results=result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("pins",nargs=3)
    args=p.parse_args()
    print(json.dumps(audit(args.root,args.pins),sort_keys=True,allow_nan=False))
