"""Post-hoc description of paired Mistral losses. Not a new performance or quality gate."""
from argparse import ArgumentParser
import json
import math
from pathlib import Path

from audit_qconfirm import audited_windows
from harpq.lazy_experts import bound_bytes
from harpq.qconfirm import window_risk, tail_overlap


QUALITY_PINS={
    "wikitext":"83d280c497122130c4b499e75619c3913e9bd55803802bd85f74ab413e231fcf",
    "shakespeare":"b10566c9db93d8f1c82e2d0a326c3518f06db2ba968f06e73ad28e99eee21b5c",
}


def describe(name,root,lang,anchor,raw):
    pin=QUALITY_PINS[name]
    old=json.loads(bound_bytes(root/"quality.json",pin,65536))
    seal=old["seal"] if name=="shakespeare" else None
    f,w,_=audited_windows(root,lang,anchor,old["pins"],raw,seal)
    if f["panel"]!=old["panel"]:raise ValueError("changed panel")
    result={}
    for arm in ("external","staticmicro","dynamic472"):
        row=window_risk(w["micro"],w[arm])
        if row["wins"]!=old["primary"][arm]["wins"] or not math.isclose(
                row["panel_pct"],old["primary"][arm]["ppl_pct"],abs_tol=1e-12,rel_tol=0):
            raise ValueError("does not reconcile to original paired study")
        result[arm]={k:round(v,6) if isinstance(v,float) else v for k,v in row.items()}
    overlap={k:tail_overlap(w["micro"],w[k],w["external"]) for k in ("dynamic472","staticmicro")}
    return dict(quality_receipt=pin,panel=f["panel"],windows=512,targets_per_window=64,
                comparisons=result,external_tail_overlap=overlap)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("wiki","shakespeare","lang","anchor"):p.add_argument(k,type=Path)
    p.add_argument("--raw",action="store_true",help="also rehash external logits and recompute their losses")
    a=p.parse_args()
    out={k:describe(k,root,a.lang,a.anchor,a.raw) for k,root in
         (("wikitext",a.wiki),("shakespeare",a.shakespeare))}
    print(json.dumps(out,sort_keys=True,allow_nan=False))
