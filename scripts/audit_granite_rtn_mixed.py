"""Replay the registered cross-fit, score, frame-fallback and full-logit demand tests on CPU."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_rtn8 import GROUP_REPORT
from audit_granite_selected import REF,data
from harpq import granite_rtn_wire as wire
from harpq.granite_progressive import BF16_INDEX,name_for,quality_delta
from harpq.granite_selected import counts_from_routes,replay_choices,check_io

MANIFEST="6847d2df20667fbb332b18648aa7ca68e4deba4e94f2aca0457ca416af99e75f"
PINFILE=Path(__file__).resolve().parents[1]/"docs/evidence/granite-rtn-mixed.sha256"


def pricing(part,depth):
    cols={"input":1024,"output":512}[part]
    return tuple(8*sum(f(cols,s) for s in range(depth)) for f in (wire.frame_size,wire.length))


def audit(root):
    pins={p:h for h,p in (line.split() for line in PINFILE.read_text().splitlines())}
    def receipt(k):
        p=f"rtn-mixed-v1/{k}/result.json";return read(root/p,pins[p])
    def folder(k):return root/"rtn-mixed-v1"/k
    one=root/"route-deterministic-v2";r=read(one/"result.json",REF)
    with data(one/"bf16-repeat.npz",r["live_pins"]["bf16"]) as f:base_a=f["plain0"]
    two=root/"group-deterministic-v1";r=read(two/"audit.json",GROUP_REPORT)
    g=read(two/"a/bf16/result.json",r["pins"][0])
    require((g["arm"],g["gpu"],g["panel"],g["deterministic"])==("bf16",GPU,GROUP_DEV,True),"B control")
    with data(two/"a/bf16/quality.npz",g["quality"]) as f:base_b=f["loss"]
    rt=read(root/"rtn-anchor-v1/result.json","ba2661a607e9011d462af1ae6ba8b14cb99bed35cc27a6646f234dab37f3cce0")
    panel_a=read(root/"dev/panel.json",DEV);panel_b=read(root/"group-dev/panel.json",GROUP_DEV)
    def grams(rows):return {tuple(r[i:i+12]) for r in rows for i in range(len(r)-11)}
    require(all(abs(i-j)>=129 for i in panel_a["starts"] for j in panel_b["starts"]) and
            grams(panel_a["rows"]).isdisjoint(grams(panel_b["rows"])),"training panels overlap")
    counts={};fitpins={}
    for panel in ("A","B"):
        cell="w6-"+panel;r=receipt(cell);fitpins[panel]=pins[f"rtn-mixed-v1/{cell}/result.json"]
        with data(folder(cell)/"witness.npz",r["witness"]) as f:ids=f["ordered"]
        counts[panel]=counts_from_routes(ids)
        require(ids.shape==(4096,24,8) and np.array_equal(counts[panel],r["counts"]),"invalid W6 frequencies")
    panels={}
    for j,(panel,pin,other,base) in enumerate((("A",DEV,"B",base_a),("B",GROUP_DEV,"A",base_b))):
        losses={"bf16":base}
        for arm in ("w4","w6","w8","rtn4","rtn6","static","dynamic"):
            cell=arm+"-"+panel;r=receipt(cell);mix=arm in ("static","dynamic")
            require((r["gpu"],r["arm"],r["mode"],r["panel"],r["fit"])==
                    (GPU,arm,"quality",pin,fitpins[other] if mix else None),"wrong quality arm/fit")
            with data(folder(cell)/"quality.npz",r["quality"]) as f:loss,pred,routes=[f[k] for k in ("loss","pred","routes")]
            require(loss.shape==pred.shape==(64,64) and np.isfinite(loss).all() and loss.min()>=0 and
                    0<=pred.min()<=pred.max()<49152 and routes.shape==(64,64,24,8) and
                    routes.max()<32 and np.all(np.diff(routes.astype(int),axis=-1)>0),"invalid panel arrays")
            if arm=="w8":require(r["quality"]==rt["quality"][j],"standalone RTN8 endpoint mismatch")
            if mix or arm=="w6":
                with data(folder(cell)/"witness.npz",r["witness"]) as f:
                    ordered=f["ordered"]
                    require(np.array_equal(np.sort(ordered,axis=-1),routes.reshape(4096,24,8)),"route replay")
                    if mix:replay_choices(ordered,f["applied"],arm,counts[other])
            losses[arm]=loss
        vs={k:quality_delta(losses["dynamic"],losses[k],64) for k in ("bf16","w6","static","w8")}
        panels[panel]=dict(ppl={k:float(np.exp(v.mean())) for k,v in losses.items()},dynamic_vs=vs,
                           pass_all=vs["bf16"]["upper95_ratio"]<=1.01 and
                           all(vs[k]["upper95_ratio"]<1 for k in ("w6","static")))
    for variant in ("pack","fallback"):
        p=f"rtn-wire-v1/checks/{variant}.json";r=read(root/p,pins[p])
        cells=[]
        for l,e in ((0,0),(23,31)):
            for part in ("input","output"):
                for req in range(1,5):
                    d=min(req,2) if variant=="fallback" else req
                    cells.append([name_for(l,e,part),req,d,*pricing(part,d)])
        require((r["gpu"],r["manifest"],r["source"],r["fallback"],r["cells"])==
                (GPU,MANIFEST,BF16_INDEX,variant=="fallback",cells),"bad physical prefix witness")
    physical={}
    for arm in ("static","dynamic"):
        saved=None
        for kind,mode in (("G","greedy"),("P","stream")):
            cell=f"{arm}-{kind}";r=receipt(cell);d=folder(cell)
            require((r["gpu"],r["arm"],r["mode"],r["fit"])==(GPU,arm,mode,fitpins["B"]),"wrong greedy arm")
            z=data(d/"greedy.npy",r["greedy"])
            with data(d/"witness.npz",r["witness"]) as w:ids,ap=w["ordered"],w["applied"]
            high=replay_choices(ids,ap,arm,counts["B"])
            require(z.shape==(14,49152) and np.isfinite(z).all() and ids.shape==(14,24,8) and
                    np.array_equal(np.sort(ids,axis=-1).transpose(1,0,2),r["routes"]),"greedy route and logit inventory")
            if kind=="G":
                require(not r["io"] and r["panel"]==DEV,"wrong greedy oracle")
                saved=(r,ids,ap,z);continue
            old,oid,oap,oz=saved
            require(r["manifest"]==MANIFEST and r["codec"]==wire.MAGIC.decode() and
                    all(r[k]==old[k] for k in ("inputs","generated","greedy")) and
                    np.array_equal(ids,oid) and np.array_equal(ap,oap) and np.array_equal(z,oz),"physical parity")
            total=np.zeros((14,2),dtype="i8");require(len(r["io"])==24,"layer inventory")
            for i,pair in enumerate(r["io"]):
                require(len(pair)==2 and all(len(part)==14 for part in pair),"incomplete trace")
                for t in range(14):total[t]+=check_io(ids[t,i],high[t,i],[p[t] for p in pair],pricing=pricing)
            require(np.all(total==total[0]),"unequal token budget")
            physical[arm]=dict(file=int(total[0,0]),h2d=int(total[0,1]),logits=z.size,matrix_reads=14*24*8*2,
                               resident_params=r["resident_params"])
    require(physical["static"]==physical["dynamic"],"unmatched physical controls")
    return dict(panels=panels,physical=physical,promote=all(v["pass_all"] for v in panels.values()),
                manifest=MANIFEST,targets_per_panel=4096)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path)
    print(json.dumps(audit(p.parse_args().root),sort_keys=True,allow_nan=False))
