"""Describe uncovered proof intervals in the sealed two-row witnesses, not serving clocks."""
from bisect import bisect_right
import json
from pathlib import Path
import statistics
from harpq.integrity import sha256_file as H
from exchange_addresses import guarded_window
from stream_spans import _union,without_device


def diagnose(root):
    witness=json.loads((root/"witness.json").read_bytes());out={}
    for mode,arm in witness["arms"].items():
        p=root/("w."+mode);pins=arm["pins"]
        for file,key in (("gpu.tsv","gpu"),("temporal.jsonl","temporal"),("addresses.jsonl","addresses")):
            assert H(p/file)==pins[key]
        def lines(name):
            with (p/name).open() as f:return [json.loads(line) for line in f]
        addr=lines("addresses.jsonl");tr=lines("temporal.jsonl")[9:]
        assert len(tr)==len(addr)==18
        windows=[guarded_window(v[5],10_000_000) for v in addr];starts=[x for x,_ in windows]
        gpu=[[] for _ in addr]
        with (p/"gpu.tsv").open() as f:
            for line in f:
                a,b,_,_=line.split("\t");a,b=int(a),int(b);i=bisect_right(starts,a)-1
                if i>=0 and a<windows[i][1]:
                    assert a<b<=windows[i][1];gpu[i].append((a,b))
        rows=[]
        for i,(v,events) in enumerate(zip(addr,tr,strict=True)):
            if i%9==0:continue
            assert v[:2]==[40+i//9,i%9]
            reads=[(s,e) for tag,r,k,s,e in events if tag=="read"]
            shared=[*reads,*gpu[i]]
            proof=[[(s,e) for tag,r,k,s,e in events if tag=="verify" and k==stage] for stage in range(3)]
            assert list(map(len,proof))==[448,448,0 if i%9 in (4,5,6) else 224]
            all_proofs=sum(proof,[])
            results=[without_device(g,shared) for g in proof]
            assert sum(results)==without_device(all_proofs,shared) and all(0<=v<=_union(g) for v,g in zip(results,proof))
            rows.append(results+[without_device(reads,all_proofs+gpu[i])])
        assert len(rows)==16
        out[mode]=dict(zip(("base_proof_ms","mid_proof_ms","tail_proof_ms","coupled_read_only_ms"),
                           [statistics.mean(x)/1e6 for x in zip(*rows,strict=True)]))
    return dict(witness=H(root/"witness.json"),means=out)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence checks require assertions")
    print(json.dumps(diagnose(Path.cwd()),allow_nan=False,sort_keys=True))
