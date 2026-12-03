"""Paired NLL decomposition; preserve whole histories as bootstrap units."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from middle_history import decompose
from middle_language import pair_effect


def checked(path,pin):
    data=path.read_bytes();assert sha256(data).hexdigest()==pin
    return json.loads(data)


def reference(root,pin,name,inputs):
    rec=checked(root/"result.json",pin)
    path=root/name
    assert rec["inputs"]==inputs and sha256(path.read_bytes()).hexdigest()==rec["output"]
    with np.load(path,allow_pickle=False) as z:return z["lz"][:,15:24]-z["known"][:,15:24]


def audit(pins):
    assert len(pins)==4
    root=Path(os.environ["FROZEN"]);rows={};scopes=set()
    old=checked(root/"language-dual.json","fdcaf330474626b964af2e7165d1033ab80a23828e1895961e206a957104bdf1")
    for arm,pin in zip(("lhl","hhh","lhh","hhl"),pins,strict=True):
        v=checked(Path(f"language-{arm}.json"),pin)
        assert all(v[k]==old[k] for k in ("gpu","input","plan","gguf","native_lib","groups","common","source_stages","targets","layers"))
        assert v["arm"]==arm and 0<v["host_peak"]<=4<<30 and 0<v["gpu_peak"]<=8<<30
        ev=dict(l.split() for l in v["events"].splitlines());assert ev["oom"]==ev["oom_kill"]=="0"
        path=Path(f"language-{arm}.npy");raw=path.read_bytes();assert sha256(raw).hexdigest()==v["sha"]
        if arm=="lhl":assert v["sha"]==old["sha"] and raw==(root/"language-dual.npy").read_bytes()
        scopes.add(v["scope"]);rows[arm]=np.load(path,allow_pickle=False)
    assert len(scopes)==4
    q4=Path(os.environ["R"]).parent/"q4-native"
    rows["external"]=reference(q4,"f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d","q4.npz",old["input"])
    highdir=next(p for p in root.parents if p.name=="tail-resident.X0vHb7")/"quality"
    high=reference(highdir,"77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640","graph.npz",old["input"])
    gap=float(abs(rows["hhh"]-high).max());assert gap<.004
    parts=decompose(rows)
    np.testing.assert_allclose(sum(parts.values()),(rows["lhl"]-rows["external"]).mean(1),atol=1e-14,rtol=0)
    ix=np.random.default_rng(620741).integers(64,size=(10000,64))
    def interval(x):
        assert x.shape==(64,)
        return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]
    h,a,b,f=(rows[k] for k in ("hhh","lhh","hhl","lhl"))
    stats={"history_on_high":interval((a-h)[:,3:7].mean(1))}
    for j in (7,8):
        late_high=(b-h)[:,j];late_low=(f-a)[:,j]
        stats[f"late_given_high_{j}"]=interval(late_high)
        stats[f"late_given_low_{j}"]=interval(late_low)
        stats[f"interaction_{j}"]=interval(late_low-late_high)
    front=checked(Path("../frontier.json"),"a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d")
    matched=checked(root/"same-table.json","cb9d6d4ab182517e4583ac4e15c9460de0c2a4e40be5665b454aef58a919dd02")
    full=front["full"];saving,rem=divmod(full-matched["dual"]["progressive_request"],5);assert rem==0
    effects={k:pair_effect(v,rows["external"]) for k,v in rows.items() if k!="external"}
    return dict(ppl={k:float(np.exp(v.mean())) for k,v in rows.items()},effects_vs_q4=effects,
                external_pass={k:max(v[1:])<=1 for k,v in effects.items()},
                matched_request_bytes={k:full-saving*n for k,n in (("hhh",0),("lhh",3),("hhl",2),("lhl",5))},
                nll_decomposition={k:interval(v) for k,v in parts.items()},phase_nll=stats,
                positions=576,max_fixed_high_ref_error=gap,scheduled_bitwise_replay=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(audit(sys.argv[1:]),sort_keys=True,allow_nan=False))
