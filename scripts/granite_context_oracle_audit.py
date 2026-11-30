"""Weight-free audit of every 32-position dense history before native admission."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import GPU,read,require
from audit_granite_workload import CONTEXT32,SLOTS
from harpq.granite_full import exact_rows,verify_greedy
from harpq.granite_past import PAST_PINS
from harpq.granite_rtn_placement import replay
from harpq.granite_selected import replay_choices
from harpq.integrity import sha256_file


def audit(root,pin):
    pr=root.parent.parent;panel=read(root/"input/prompts.json",CONTEXT32);d=root/"oracle";o=read(d/"oracle.json",pin)
    require((o["gpu"],o["policy"],o["positions"],o["prompts"])==(GPU,"dynamic",32,CONTEXT32),"wrong engine/policy")
    old=[r for k,h in PAST_PINS.items() for r in read(pr/"past8-v1/inputs"/(k+".json"),h)["rows"]]
    require(panel["warmups"]==[r[:16] for r in old[:2]],"warmups")
    for i,h in enumerate(panel["prior"]):
        f=root.parent/"workload16-v1/oracle"/f"ids-{i}-0.txt";require(sha256_file(f)==h,"wrong prior IDs")
        old.extend([list(map(int,v.split())) for v in f.read_text().splitlines()])
    def grams(row):return {tuple(row[j:j+4]) for j in range(len(row)-3)}
    used=set().union(*(grams(r) for r in old));prompts=panel["warmups"]+panel["prompts"]
    n=panel["length"]
    for i,(s,row) in enumerate(zip(panel["starts"],panel["prompts"],strict=True)):
        g=grams(row);require(n*i//16<=s<=n*(i+1)//16-16 and used.isdisjoint(g),"stratum or reused fourgram");used.update(g)
    require(len(prompts)==18 and all(len(row)==16 for row in prompts),"incomplete panel")
    require(sha256_file(d/"scores.f32")==o["scores"] and sha256_file(d/"applied.u8")==o["applied"],"unsealed tensors")
    scores=np.memmap(d/"scores.f32","<f4",mode="r").reshape(18,32,49152)
    for z,ids,w,p in zip(scores,o["inputs"],o["witness"],prompts,strict=True):
        require(all(exact_rows(z,w["logits"])),"row hash")
        verify_greedy(z,ids,p)
    routes=np.asarray([w["ordered"] for w in o["witness"]]).reshape(18,32,24,8)
    masks=np.fromfile(d/"applied.u8","u1").reshape(2,18*32,24)
    replay_choices(routes.reshape(-1,24,8),masks,"dynamic",np.zeros((24,32),int))
    seals={}
    for wave in (0,1):
        subset=o["inputs"][2+8*wave:10+8*wave]
        for reverse in (0,1):
            rows=o["inputs"][:2]+(subset[::-1] if reverse else subset)
            raw="".join(" ".join(map(str,row))+"\n" for row in rows).encode()
            f=d/f"ids-{wave}-{reverse}.txt";require(f.read_bytes()==raw,"changed native ID stream")
            seals[f.name]=sha256(raw).hexdigest()
    order=read(pr/"rtn-cache-v1/ranks.json",SLOTS)["frequency"]
    return dict(panel=CONTEXT32,oracle=pin,ids=seals,score_rows=18*32,scored_prompt_rows=16*32,
                greedy_ids=16*16,ordered_layer_rows=16*32*24,projection_requests=16*32*384,
                forecast_whole_measured_requests={str(g):replay(routes[2:],order,g,2*g) for g in (1,2)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("pin")
    a=p.parse_args();print(json.dumps(audit(a.root,a.pin),sort_keys=True,allow_nan=False))
