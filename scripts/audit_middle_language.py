"""Score the actual observed tokens; never compare PPL from different histories."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import numpy as np
from audit_middle_purchase import array,checked
from middle_language import pair_effect


def file_sha(path):
    with path.open("rb") as f:
        import hashlib
        return hashlib.file_digest(f,"sha256").hexdigest()


def audit(pins):
    assert len(pins)==3
    rows={};recs={}
    for arm,pin in zip(("prior","split","dual"),pins,strict=True):
        v=checked(Path(f"language-{arm}.json"),pin)
        assert (v["arm"],v["layers"],v["targets"],v["common"])==(arm,32,576,227)
        assert v["source_stages"]==[448,448,224] and v["gpu"]=="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
        assert 0<v["gpu_peak"]<=8<<30 and 0<v["host_peak"]<=4<<30
        ev=dict(s.split() for s in v["events"].splitlines());assert ev["oom"]==ev["oom_kill"]=="0"
        rows[arm]=array(f"language-{arm}.npy",v["sha"])
        assert rows[arm].shape==(64,9) and v["ppl"]==float(np.exp(rows[arm].mean()))
        recs[arm]=v
    assert all(len({v[k] for v in recs.values()})==1 for k in ("plan","gguf","native_lib","input"))
    assert len({v["scope"] for v in recs.values()})==3
    prior=checked(Path(os.environ["TWIN"])/"first-use.OqpVyS/language/0.paired.json",
                  "235577f0d4b7891ad7467cf3966201a01f01c07e8856ccd821682d88c91d943f")
    old=np.concatenate([np.asarray([s[1] for s in batch["steps"]]).T for batch in prior["rows"]])
    gap=float(np.max(abs(rows["prior"]-old)));assert gap==recs["prior"]["old_max_abs"] and gap<.004
    r=Path(os.environ["R"]).parent/"q4-native"
    ref=checked(r/"result.json","f2e4aa5cc32a074f416859c2a0018fe057f329677e33a7a10ff678eb1e2ef06d")
    f=Path(os.environ["I"]);assert file_sha(f)==ref["inputs"]==recs["prior"]["input"]
    ids=np.fromfile(f,"<i8").reshape(64,64);assert file_sha(r/"q4.npz")==ref["output"]
    with np.load(r/"q4.npz",allow_pickle=False) as z: q=z["lz"][:,15:24]-z["known"][:,15:24]
    for start,pins in zip((0,32),ref["parts"],strict=True):
        raw=r/f"part{start}.f32";log=r/f"part{start}.stderr"
        wire=" ".join(map(str,ids[start:start+32].ravel())).encode("ascii")
        assert [sha256(wire).hexdigest(),file_sha(raw),file_sha(log)]==pins and raw.stat().st_size==262144000
        mat=np.memmap(raw,"<f4","r",shape=(32,64,32000))
        for j in range(32):
            x=mat[j,15:24].astype("f8");m=x.max(1)
            nll=m+np.log(np.exp(x-m[:,None]).sum(1))-x[np.arange(9),ids[start+j,16:25]]
            np.testing.assert_allclose(nll,q[start+j],rtol=0,atol=1e-12)
    rows["q4"]=q
    effects={a:{b:pair_effect(rows[a],rows[b]) for b in rows if b!=a} for a in ("split","dual")}
    return dict(ppl={a:float(np.exp(v.mean())) for a,v in rows.items()},effects=effects,
                external_pass={a:max(e["q4"][1:])<=1 for a,e in effects.items()},
                improved_over_prior={a:max(e["prior"][1:])<0 for a,e in effects.items()},
                old_control_max_abs=gap,rows=64,targets=576,source_groups=[recs[a]["groups"] for a in ("prior","split","dual")])


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require assertions")
    print(json.dumps(audit(sys.argv[1:]),sort_keys=True,allow_nan=False))
