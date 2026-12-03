"""Separate the learned mask's language quality from its physical source representation."""
import json
from pathlib import Path
import numpy as np
from audit_middle_purchase import checked,prices
from middle_dual import fixed_dual
from middle_language import table


def run():
    plan=checked(Path("budget.json"),"74dd715a90b38d03c70cf2e288520ab240a900fb59e05438b8e39465ad67b54c")
    lang=checked(Path("language-summary.json"),"1bcfeb967295a2ae0ad4d6f9af5a8c0d2d04cdda8874cf77863aeac773951da7")
    c=checked(Path("../census.json"),"19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0")
    w,extra,s,small=prices()
    assert c["price"]["index"]==[73728,32768]
    split_pack=73728+sum(sum(r["lengths"][:3]) for r in c["records"])
    flat_pack=32768+int(s.sum())
    out={}
    for arm in ("split","dual"):
        mask=table(arm,plan)
        progressive=w["full"]-5*int(extra[~mask].sum())
        flat,storage=fixed_dual(w["flat"],s,small,mask,5)
        assert (progressive if arm=="split" else flat)==plan[arm]["whole"]
        assert np.array_equal(small[1::2],np.array([r["lengths"][0] for r in c["records"]]).reshape(32,14)[1::2])
        out[arm]=dict(progressive_request=progressive,flat_request=flat,progressive_gate_pack=split_pack,
                      flat_gate_pack=flat_pack+storage,extra_flat_storage=storage,ppl=lang["ppl"][arm],
                      progressive_wire_saving=1-progressive/flat,
                      progressive_gate_storage_saving=1-split_pack/(flat_pack+storage))
    return out


if __name__=="__main__":
    if not __debug__: raise RuntimeError("require assertions")
    print(json.dumps(run(),sort_keys=True,allow_nan=False))
