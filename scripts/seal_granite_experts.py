import argparse
import json
from pathlib import Path
from harpq.granite_experts import inventory
from harpq.integrity import sha256_file

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("assets",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    result=inventory(a.assets)
    with a.out.open("x") as f:json.dump(result,f,sort_keys=True)
    print(sha256_file(a.out),len(result["tensors"]),result["weight_bytes"])
