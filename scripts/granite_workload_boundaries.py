"""Identify first differing BF16 boundary per prompt in sealed original debug repeats."""
import argparse,json
from pathlib import Path
import numpy as np
from audit_granite_control import require
from audit_granite_workload import ORACLE
from harpq.integrity import sha256_file


def audit(root,pins):
    def boundary(name,n):
        p=root/name;require(sha256_file(p)==pins[name],"changed diagnostic")
        return np.memmap(p,"<u2",mode="r").reshape(n,7,24,6,1024)
    require(sha256_file(root/"ref-debug/oracle.json")==ORACLE,"changed dense diagnostic")
    dense=boundary("ref-debug/boundary.bin",18);rows=[]
    for wave in range(2):
        name=f"debug-{wave}";native=boundary(name+"/boundary.bin",10)
        for f in ("scores.bin","routes.bin","io.txt"):
            require(sha256_file(root/name/f)==sha256_file(root/f"q-zero-{wave}"/f),"debug changed worker")
        for i,q in enumerate([0,1]+list(range(2+8*wave,10+8*wave))):
            delta=dense[q]!=native[i]
            first=np.argwhere(delta)
            if len(first):
                t,l,op,k=first[0]
                rows.append(dict(prompt_index=q-2,token=int(t),layer=int(l),op=("input","input_norm","context",
                    "attention","post_attention","post_attention_norm")[op],first_channel=int(k),different=int(delta[t,l,op].sum())))
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("ledger",type=Path)
    a=p.parse_args();pins={n:h for h,n in (s.split() for s in a.ledger.read_text().splitlines())}
    print(json.dumps(audit(a.root,pins),sort_keys=True))
