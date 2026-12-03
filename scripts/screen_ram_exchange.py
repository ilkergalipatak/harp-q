"""Rebuild the RAM plan from the sealed disk index and the real model's meta-module order."""
import json
import os
from pathlib import Path
from harpq.integrity import sha256_file as digest
from harpq.mistral_gguf_control import layout
from run_thin_mistral import g
from thin_common_bank import INDEX
from thin_packed_graph import placement
from ram_exchange import choose_exchange
try:from harpq.thin_common import extents
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_common":raise
    from thin_common import extents

PARENT="6c574383163696d4fe6bd11a4c86f415665a42f7174ecce328dae1f19a6be86a"
PROFILE="d3436cb8089ee9a76de34f1cc9d17706ff914cb71bec21b656e0e1f5be858bc1"
GROUP=8*(327680+139264)


def screen():
    fr,op,twin=(Path(os.environ[k]) for k in ("FR","OP","TWIN"))
    assert digest(fr/"report.json")==PARENT and digest(op/"report.json")==PROFILE
    assert digest(twin/"common.json")==INDEX
    meta=json.loads((twin/"common.json").read_bytes());spec=layout()
    sizes=extents(meta["rows"],meta["size"])
    _,_,order,_,_=g.anchor_skeleton({n:{"shape":list(v[1])} for n,v in spec.items() if not n.endswith(".weight")},None)
    live={n:sizes[spec[n][0]][1] for n in order if spec[n][0] in sizes}
    gpu=placement(live,live,1024<<20);host=placement([n for n in live if n not in gpu],live,384<<20)
    assert (len(live),len(host),sum(host.values()),len(gpu),sum(gpu.values()))==(160,29,400490496,87,1073479680)
    names,indices=choose_exchange(host,GROUP,448);give={n:host[n] for n in names}
    rows=[8*i for i in indices];paid=sum(give.values())
    assert paid==len(rows)*GROUP and len(rows)==len(set(rows))
    steps=json.loads((op/"report.json").read_bytes())["steps"]
    assert len(steps)==72 and all(s["read_sources_B"]["read_coupled"]==448*GROUP for s in steps)
    return dict(parent=PARENT,profile=PROFILE,common_index=INDEX,donors=give,rows=rows,
                group_bytes=GROUP,paid=paid,host_remaining=sum(host.values())-paid,
                decode_extra_common=[paid,len(names)],decode_saved_coupled=[paid,len(rows)],
                cold_net=[0,0],decode_net=[0,len(names)-len(rows)],release_net=[0,0])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    print(json.dumps(screen(),sort_keys=True))
