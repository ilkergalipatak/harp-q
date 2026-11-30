"""Independent, no-GPU replay of the pre-registered paired development context experiment."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_dev import DEV,GROUP_DEV
from audit_granite_rtn8 import GROUP_REPORT
from audit_granite_rtn_mixed import PINFILE
from audit_granite_selected import REF,data
from granite_external_run import RECORD
from granite_q4_control import Q6
from granite_past_q6 import COLD,EXE
from harpq.granite_past import FIT_FOR,PAST_PINS
from harpq.granite_pressure import position_excess,compare_panel
from harpq.granite_progressive import quality_delta
from harpq.granite_selected import replay_choices
from harpq.integrity import sha256_file


def bf16(pr,k):
    if k=="A":
        d=pr/"route-deterministic-v2";r=read(d/"result.json",REF)
        with data(d/"bf16-repeat.npz",r["live_pins"]["bf16"]) as z:return z["plain0"],z["plain1"]
    d=pr/"group-deterministic-v1";r=read(d/"audit.json",GROUP_REPORT)
    d=d/"a/bf16";r=read(d/"result.json",r["pins"][0])
    with data(d/"quality.npz",r["quality"]) as z:return z["loss"],z["pred"]


def audit(root,ledger):
    pins={name:h for h,name in (s.split() for s in ledger.read_text().splitlines())}
    pr=root.parent;mix=pr/"rtn-mixed-v1"
    require(sha256_file(PINFILE)=="b441b9c75fabdec87bff1760c30567cec88fe55185fbe01273797105980abda2","mixed ledger")
    oldpins={name:h for h,name in (s.split() for s in PINFILE.read_text().splitlines())}
    qdir=root/"q6/scores";q=read(qdir/"result.json",pins["q6/scores/result.json"])
    require((q["model"],q["gpu"],q["layers"],q["inputs"],q["exe"])==(Q6,GPU,4,PAST_PINS,EXE),"wrong external control")
    panels={}
    for k,oldpin,dataset,other in (("A",DEV,"dev","B"),("B",GROUP_DEV,"group-dev","A")):
        rows=np.asarray(read(root/"inputs"/(k+".json"),PAST_PINS[k])["rows"])
        original=np.asarray(read(pr/dataset/"panel.json",oldpin)["rows"])
        require(rows.shape==(64,73) and np.array_equal(rows[:,8:],original),"shifted inputs or targets")
        fit=read(mix/("w6-"+other)/"result.json",FIT_FOR[k]);counts=np.asarray(fit["counts"],dtype="i8")
        values={0:{},8:{}};checked=0
        for arm in ("bf16","dynamic","static"):
            d=root/(arm+"-"+k);r=read(d/"result.json",pins[d.name+"/result.json"])
            require((r["arm"],r["panel"],r["gpu"],r["fit"])==
                    (arm,PAST_PINS[k],GPU,None if arm=="bf16" else FIT_FOR[k]),"arm/fit mismatch")
            if arm=="bf16":cold_loss,cold_pred=bf16(pr,k)
            else:
                rel="rtn-mixed-v1/"+d.name+"/result.json";old=read(pr/rel,oldpins[rel])
                with data(mix/d.name/"quality.npz",old["quality"]) as z:cold_loss,cold_pred=z["loss"],z["pred"]
            for width in (0,8):
                with data(d/f"prefix{width}.npz",r[str(width)]) as z:
                    loss,pred=z["loss"],z["pred"];require(np.array_equal(z["targets"],original[:,1:]) and
                            loss.shape==pred.shape==(64,64) and np.isfinite(loss).all() and
                            loss.min()>=0 and pred.min()>=0 and pred.max()<49152,"invalid quality stream")
                    if not width:require(np.array_equal(loss,cold_loss) and np.array_equal(pred,cold_pred),"cold control changed")
                    if arm!="bf16":
                        o,a=z["ordered"],z["applied"];require(o.shape==(64*(64+width),24,8),"prefix or target routes missing")
                        replay_choices(o,a,arm,counts);checked+=o.shape[0]*24
                        if not width:
                            with data(mix/d.name/"witness.npz",old["witness"]) as w:
                                require(np.array_equal(o,w["ordered"]) and np.array_equal(a,w["applied"]),"cold routing changed")
                    values[width][arm]=loss
        panel={}
        for width,arms in values.items():
            f=qdir/f"{k}{width}.bin";h=q[k+str(width)];require(sha256_file(f)==h and (width or h==COLD[k]),"Q6 mismatch")
            x=np.fromfile(f,RECORD).reshape(64,64)
            require(np.array_equal(x["target"],original[:,1:]) and np.isfinite(x["loss"]).all() and x["loss"].min()>=0 and
                    x["pred"].min()>=0 and x["pred"].max()<49152,"invalid Q6 record")
            dyn,sta=arms["dynamic"],arms["static"];q6=compare_panel(arms["bf16"],dyn,x["loss"],"q6")
            panel[str(width)]=dict(ppl={**q6["ppl"],"static":float(np.exp(sta.mean()))},q6=q6,
                dynamic_vs_static=quality_delta(dyn,sta,64),dynamic_vs_bf16=quality_delta(dyn,arms["bf16"],64),
                position_static_minus_dynamic=position_excess(sta,dyn),position_q6_minus_dynamic=position_excess(x["loss"],dyn))
        panel["checked_layer_positions"]=checked;panels[k]=panel
    return dict(panels=panels,all_warm_superior=all(p["8"]["dynamic_vs_static"]["upper95_ratio"]<1 for p in panels.values()),
                warm_q6_equivalent=all(p["8"]["q6"]["equivalent"] for p in panels.values()),
                scored_targets_per_condition=8192,independent_data_used=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("ledger",type=Path)
    a=p.parse_args();print(json.dumps(audit(a.root,a.ledger),sort_keys=True,allow_nan=False))
