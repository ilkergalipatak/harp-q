"""Create 32 private HQLF0001 tables and physical pages; preserve W4/W6 row bits exactly."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from harpq.anchor_packets import frame,read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from harpq.qgroup import reorder_chunks
from harpq.qleaf import build_table
from harpq.qswap import MAP
from qgroup_study import CRC,MANIFEST,write


def package(a):
    if sha256_file(a.crc)!=CRC:raise ValueError("wrong CRC")
    crc=native_checksum(a.crc);mats=json.loads(bound_bytes(a.packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    with np.load(BytesIO(bound_bytes(a.maps,MAP,2<<20)),allow_pickle=False) as z:perms=z["p"]
    if perms.shape!=(32,14336):raise ValueError("geometry")
    a.out.mkdir(mode=0o700);table={}
    for i,p in enumerate(perms):
        n=f"model.layers.{i}.mlp.up_proj";m=mats[n];c=4096
        src=[parts for _,parts,_ in read_matrix(a.packs,n,m,3,crc)]
        if len(src)!=112 or any(len(b)!=3 for b in src):raise ValueError("incomplete source")
        grouped=reorder_chunks(src,c,p)
        if reorder_chunks(grouped,c,np.argsort(p))!=src:raise ValueError("changed compressed row")
        del src
        paths=[a.out/(n+"."+s) for s in ("0","1","pages","table")]
        parents=[];pages=[]
        with paths[0].open("xb") as f0,paths[1].open("xb") as f1,paths[2].open("xb") as fp:
            for j,b in enumerate(grouped):
                h=bytes(32)
                for stage,f in enumerate((f0,f1)):
                    blob=frame(n,128*j,c,stage,h,b[stage],crc);f.write(blob);h=sha256(blob).digest()
                parents.append(h);fp.write(b[2]);pages.extend(b[2][t:t+4096] for t in range(0,len(b[2]),4096))
        data=build_table(n,MAP,parents,pages,crc)
        with paths[3].open("xb") as f:f.write(data)
        if [p.stat().st_size for p in paths[:2]]!=m["size"][:2] or paths[2].stat().st_size!=3584*4096:
            raise ValueError("different framing")
        table[n]=dict(shape=m["shape"],size=m["size"],sha=[sha256_file(p) for p in paths[:2]]+[None,None],
                      pages=sha256_file(paths[2]),catalog=sha256(data).hexdigest(),table_bytes=len(data))
    write(a.out/"result.json",dict(map=MAP,manifest=MANIFEST,matrices=table))
    print(sha256_file(a.out/"result.json"),flush=True)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","maps","crc","out"):p.add_argument(k,type=Path)
    package(p.parse_args())
