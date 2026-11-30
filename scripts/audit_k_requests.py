"""Replay four requests without weights; compare external scores only on a genuinely shared history."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_anchor_wire import read_score_rows
from audit_k_fused import bounded, check_scores, need, npfile, sha256_file, validate_step, verify_admission, GPU
from audit_k_rank import FIRST,SECOND,THIRD,FOURTH,FIFTH,SEAL as SIXTH
from audit_k_tail import EXECUTABLE,GGUF
from harpq.anchor_wire import encode_request,score_events
from harpq.k_requests import PANEL,SEAL,KERNEL,WIRE,check_history,matched_history,common_totals
from harpq.mistral_mixed import TRAIN_SHA
from harpq.mistral_quality import token_losses
from launch_k_requests import jobs

LONG = "109227d9dd0f85e32d64f0f5d509277f69f2063575559cc0e5f073bd0e14584a"


def panel(root, priors):
    seal = bounded(root/"seal.json", SEAL)
    old = [FIRST,SECOND,THIRD,FOURTH,FIFTH,SIXTH]
    need(seal["prior"] == old and seal["ids"] == PANEL, "panel seal changed")
    rows = npfile(root/"ids.npy", PANEL)
    need(rows.shape == (4,65) and rows.dtype == np.int64 and 0 <= rows.min() <= rows.max() < 32000,"geometry")
    spans = {"train":[(i*2811494//512-64,i*2811494//512+65) for i in range(1,512)], "play":[]}
    def grams(row):
        return {tuple(row[i:i+12]) for i in range(len(row)-11)}
    seen = set()
    for folder, h in zip(priors, old, strict=True):
        m = bounded(folder/"seal.json",h)
        for name, info in m.get("panels",m).items():
            arr = npfile(folder/(name+".npy"), info.get("file",info.get("ids")))
            for r in arr:
                seen.update(grams(r))
            if name != "wiki":
                spans["play" if name=="play" else "train"].extend((x,x+65) for x in info["starts"])
    for i, row in enumerate(rows):
        key = "train" if i<2 else "play"
        source = seal["sources"][key]
        at = source["starts"][i%2]
        need(source["seed"] == (620341 if i<2 else 620342) and
             source["source"] == (TRAIN_SHA if i<2 else "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed")
             and all(b+64<=at or at+129<=a for a,b in spans[key]) and not seen & grams(row),"non-fresh text")
        seen.update(grams(row))
        spans[key].append((at,at+65))
    return rows


def external(root,row,ids,mode):
    d = root/"external"/f"r{row}-{mode}"
    r = json.loads((d/"run.json").read_bytes())
    verify_admission(GPU,r["idle"])
    need([r[k] for k in ("wire","scorer","gguf","gpu","mode","request")] ==
         [WIRE,EXECUTABLE,GGUF,GPU,mode,encode_request(ids,8,mode)],"external binding")
    stream = score_events(r["start"],r["events"],r["request"],mode)
    mat = read_score_rows(d/"scores.npy",r["scores"],32)
    need(stream == r["stream"] and mat.argmax(1).tolist() == stream["tokens"],"unbound external scores")
    for log, h in zip(("emit","score"),r["logs"],strict=True):
        path = d/(log+".log")
        need(sha256_file(path)==h and "offloaded 14/33 layers to GPU" in path.read_text(),"different external placement")
    check_history(ids,mode,stream["last_inputs"],stream["tokens"],stream["stop"])
    return mat, stream, sha256_file(d/"run.json")


def audit(root, prior, priors):
    rows = panel(root/"panel",priors)
    prev = bounded(prior/"long.json",LONG)
    need(prev["passed"] and prev["arm"]=="ahead" and prev["base"]=="chunks","old path not accepted")
    references = {g:bounded(prior/f"out/long-{g}/run.json",prev["cases"][str(g)]["raw"]) for g in (2,4)}
    cases, clips, scopes, order = {}, {}, set(), []
    for row, mode, g, arm in jobs():
        name = f"r{row}-{mode}-{g}-{arm}"
        order.extend(["START "+name,"DONE "+name])
        p = root/"out"/name
        r = json.loads((p/"run.json").read_bytes())
        verify_admission(GPU,r["idle"])
        ids = rows[row].tolist()
        ref = references[g]
        need(all(r[k]==ref[k] for k in ("gpu","seal","cert","mode","extra","empty","slots","aux","storage"))
             and (r["prompt"],r["cal"],r["history"],r["row"],r["gib"])==(ids[:16],PANEL,mode,row,g)
             and r["pid"]>0 and r["setup_ns"]>0 and r["scope"].endswith(".scope") and r["scope"] not in scopes,
             "reused scope or different candidate")
        scopes.add(r["scope"])
        mat = read_score_rows(p/"scores.npy",r["scores"],32)
        pred = mat.argmax(1).tolist()
        steps = r["steps"]
        n = len(steps)
        need(pred == [s["token"] for s in steps] and r["rows"]==[[15+n,16],[32000*n,128]],"vocabulary/score drift")
        check_history(ids, mode, [s["input"] for s in steps], pred, r["stop"])
        bills = []
        for i,s in enumerate(steps):
            expected = dict(ref["steps"][min(i,1)], input=s["input"], count=16 if i==0 else 1,
                            token=pred[i],kv=(16+i)*262144)
            bills.append(validate_step(s,expected,"fused" if arm=="ahead" else "dense",i==0,KERNEL))
        env = [r["initial"],*(s["scope"] for s in steps)]
        need(all(s["limit"] == g<<30 and 0<s["peak"]<=s["limit"] and not s["swap"] and
                 not s["events"]["oom"] and not s["events"]["oom_kill"] for s in env),"host limit")
        times = [s["ns"]/1e6 for s in steps]
        cases[name] = dict(raw=sha256_file(p/"run.json"),scores=r["scores"],stop=r["stop"],first_ms=times[0],
                           warm_ms=times[1:],bills=bills,peak=env[-1]["peak"],limit_events=env[-1]["events"]["max"])
        clips[row,mode,g,arm] = mat
    need((root/"requests.log").read_text().splitlines() == order,"wrong experiment schedule")
    result = {}
    for row, ids in enumerate(rows.tolist()):
        for mode in ("common","own"):
            p = clips[row,mode,2,"ahead"]
            need(np.array_equal(p,clips[row,mode,4,"ahead"]),"budget perturbed generation")
            internal = check_scores(p,clips[row,mode,4,"dense"])
            other, s, raw = external(root,row,ids,mode)
            pred, q4 = p.argmax(1).tolist(), s["tokens"]
            prefix,shared = matched_history(pred,q4)
            if mode=="common":
                need(len(p)==len(other),"different common length")
                shared = len(p)
            gold = np.array([ids[16:16+shared]],dtype=np.int64)
            nll = [float(token_losses(y[:shared][None],gold).mean()) for y in (p,other)] if mode=="common" else None
            result[f"r{row}-{mode}"] = dict(internal=internal,external=raw,shared=shared,prefix=prefix,
                candidate=pred,control=q4,external_stop=s["stop"],matched=sum(a==b for a,b in zip(pred[:shared],q4[:shared])),
                external_max_abs=float(np.abs(p[:shared].astype("f8")-other[:shared]).max()),nll=nll)
            # A different choice at the same input is informative; choices reached only
            # after the histories diverge are not another independent model disagreement.
            changes=[]
            for i in range(shared):
                if pred[i] != q4[i]:
                    x,y=pred[i],q4[i]
                    changes.append(dict(selection=i+1,packet_choice=x,q4_choice=y,
                        packet_margin=float(p[i,x])-float(p[i,y]),q4_margin=float(other[i,y])-float(other[i,x])))
            result[f"r{row}-{mode}"]["disagreements"]=changes
    common = {panel:common_totals([result[f"r{i}-common"] for i in indices])
              for panel,indices in (("wiki_train",(0,1)),("play",(2,3)),("all",range(4)))}
    return dict(cases=cases, requests=result, common=common, seal=SEAL, predecessor=LONG, external_timing=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("prior",type=Path)
    p.add_argument("panels",type=Path,nargs=6);a=p.parse_args()
    print(json.dumps(audit(a.root,a.prior,a.panels),sort_keys=True,allow_nan=False))
