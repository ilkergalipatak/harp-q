"""Bounded concurrent preadv vs serial extents vs one whole-file read on WSL ext4."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import fcntl
import json
import mmap
import os
from pathlib import Path
import time
import numpy as np
from audit_qleaf import audit
from harpq.anchor_packets import read_matrix, frame
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.qleaf import LeafIndex,open_pages
from harpq.qleaf_io import MODES,ORDERS,spans,analyze
from audit_qpredict import LAYOUT
from q_gate_stripes import GPU

PROOF="b44a8df4875ead31ba3348fe6650c675891a8bcdcf55d26b54588259a9f82414"
PINS=("b524addf270ae38499db7e65bd2b580420b0ad1852ce1549e1255b2aa7b1fd5b",
      "98776051fd17335b67991f432553e773e84301854133d9ef9e6e0fb2aa41bf94",
      "31e47a7fc1949dc6fe321890297fb8b8e5210fbb5f9ba9d10d9689bdd64ba987",
      "4043ca74a29fb79e7a46f24d1bf3d97a06f783a81572ce5cbdc22bf726f71e31",
      "930553ac801c2733e30e2ba42036f01631a50002b915b8e0f15530d57a6693aa")


def run(a):
    from harpq.mistral_packing import native_checksum
    from screen_k_attest import CRC
    from harpq import mixtral_wsl as wsl
    if sha256_file(a.crc)!=CRC or not hasattr(os,"preadv"):raise ValueError("requires verified native CRC and preadv")
    crc=native_checksum(a.crc)
    root=a.root; previous=json.loads(bound_bytes(root/"audit.json",PROOF,65536))
    if audit(root,PINS)!=previous:raise ValueError("primary proof drift")
    work={};parents=[];name="model.layers.2.mlp.up_proj"
    layout=json.loads(bound_bytes(a.layout/"layout.json",LAYOUT,65536))
    for row,parts,n in read_matrix(a.layout,name,layout["matrices"]["up"],2,crc):
        if len(parts)!=2:raise ValueError("missing W4 parent")
        h=bytes(32)
        for i,part in enumerate(parts):h=sha256(frame(name,row,4096,i,h,part,crc)).digest()
        parents.append(h)
    table=bound_bytes(root/"fit-fit/catalog.bin",previous["catalog"],previous["table_size"])
    catalog=LeafIndex(table,previous["catalog"],name,LAYOUT,14336)
    for p,pin in zip(("wiki","play"),PINS[-2:],strict=True):
        rr=json.loads(bound_bytes(root/("read-"+p)/"result.json",pin,65536))
        cc=json.loads(bound_bytes(root/("choose-"+p)/"result.json",rr["choices"],65536))
        buf=bound_bytes(root/("choose-"+p)/"w4.u16",cc["plans"]["4"],64*64*924*2)
        arr=np.frombuffer(buf,"<u2").reshape(64,64,924)
        for j,t in enumerate(rr["rows"]):
            ids=np.sort(arr[j*8,-1])
            if sha256(ids.tobytes()).hexdigest()!=t["ids"]:raise ValueError("different live routing")
            work[p,j]=ids.astype("i8").tolist()
    a.out.mkdir(mode=0o700)
    fd=open_pages(root/"fit-fit/pages.bin",3584)
    if fd is None:raise ValueError("missing residual file")
    records=[]
    try:
        if not fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_DIRECT:raise ValueError("not direct")
        with wsl.gpu_lock(GPU),ThreadPoolExecutor(16) as pool,mmap.mmap(-1,924*4096) as dest,mmap.mmap(-1,3584*4096) as bulk:
            idle=wsl.check_idle(GPU);small=memoryview(dest);big=memoryview(bulk)
            def measure(p,j,rep,mode):
                ids=work[p,j]
                start=time.perf_counter_ns()
                ext=spans(ids)
                def reader(chunks):
                    for lo,hi,num in chunks:
                        view=small[lo*4096:hi*4096]
                        if os.preadv(fd,[view],num*4096)!=len(view):raise OSError("short O_DIRECT extent")
                if mode=="whole":
                    if os.preadv(fd,[big],0)!=len(big):raise OSError("short full residual")
                elif mode=="serial":reader(ext)
                else:list(pool.map(reader,[ext[i::16] for i in range(16)]))
                io=time.perf_counter_ns()-start
                if mode=="whole":
                    for lo,hi,num in ext:small[lo*4096:hi*4096]=big[num*4096:(num+hi-lo)*4096]
                for k,idx in enumerate(ids):
                    catalog.verify(idx,parents[idx//32],bytes(small[k*4096:(k+1)*4096]),crc)
                total=time.perf_counter_ns()-start
                return dict(panel=p,pos=j,rep=rep,mode=mode,time_ns=total,io_ns=io,sha=sha256(small).hexdigest(),
                            calls=1 if mode=="whole" else len(ext),bytes=len(big) if mode=="whole" else len(small))
            try:
                for p in ("wiki","play"):
                    for m in MODES:measure(p,0,-1,m)
                for j in range(8):
                    for p in ("wiki","play"):
                        for rep,order in enumerate(ORDERS):
                            for m in order:records.append(measure(p,j,rep,m))
            finally:small.release();big.release()
    finally:os.close(fd)
    with (a.out/"clock.json").open("x") as f:
        json.dump(dict(proof=PROOF,idle=idle,rows=records,report=analyze(records)),f,sort_keys=True,allow_nan=False)
    print(sha256_file(a.out/"clock.json"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","layout","crc","out"):p.add_argument(k,type=Path)
    run(p.parse_args())
