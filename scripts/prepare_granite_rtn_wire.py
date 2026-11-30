"""Offline conversion; authenticate each BF16 publisher range, reuse immutable shared core."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from granite_prefix_witness import SEAL
from harpq.granite_experts import tensor_bytes
from harpq.granite_progressive import BF16_INDEX,CRC_LIB,name_for,write_matrix
from harpq import granite_rtn_wire as wire
from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from prepare_marian_bands import save


def run(a):
    inv=read(a.index,BF16_INDEX)["tensors"];old=read(a.core/"pack.json",SEAL)
    require(sha256_file(a.core/"shared.pt")==old["core"] and sha256_file(a.lib)==CRC_LIB,"bad shared core or CRC")
    crc=native_checksum(a.lib);pack=a.out/"pack";pack.mkdir(mode=0o700)
    def one(item):
        i,e,part=item;name=name_for(i,e,part)
        row=inv[f"model.layers.{i}.block_sparse_moe.{part}_linear.weight"]
        data=tensor_bytes(a.assets,row,e)
        require(sha256(data).hexdigest()==row[3][e],"wrong publisher expert interval")
        w=(np.frombuffer(data,"<u2").astype("<u4")<<16).view("<f4").reshape(row[2][1:])
        return name,write_matrix(pack,name,w,crc,encoder=wire.bodies,framer=wire.frame)
    mats={}
    with ThreadPoolExecutor(4) as pool:
        for i in range(24):
            mats.update(pool.map(one,[(i,e,p) for e in range(32) for p in ("input","output")]))
    require(len(mats)==1536,"incomplete model")
    save(a.out/"manifest.json",dict(codec=wire.MAGIC.decode(),original=BF16_INDEX,shared=old["core"],matrices=mats))
    print(sha256_file(a.out/"manifest.json"),sum(sum(v["size"]) for v in mats.values()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","index","core","lib","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
