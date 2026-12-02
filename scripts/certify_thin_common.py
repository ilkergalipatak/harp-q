"""On GPU 0 require exact vendor FP32 hashes for all common matrices and norms."""
from hashlib import sha256
import json
import os
from pathlib import Path
import numpy as np
import torch as t
from budget_scope import read_bytes
from thin_memory import host_scope, bounds
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import gpu_lock, check_idle, verify_cuda_mask
from harpq.mistral_gguf_control import hf_row_order
from thin_common_bank import StreamCommon

GPU="GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
LIMIT=2560<<20
HIGH="77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640"


def admit():
    cg=host_scope()
    idle=check_idle(GPU)
    verify_cuda_mask(GPU)
    t.cuda.set_per_process_memory_fraction(LIMIT/t.cuda.get_device_properties(0).total_memory,0)
    try:
        t.empty(LIMIT+(1<<20),device="cuda",dtype=t.uint8)
    except t.OutOfMemoryError:
        pass
    else:
        raise RuntimeError("2.5 GiB allocator rejection witness missing")
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    return cg,idle


def bank():
    try:
        from harpq.thin_common import extents, checked_read
    except ModuleNotFoundError as exc:
        if exc.name!="harpq.thin_common":raise
        from thin_common import extents, checked_read
    return StreamCommon(Path(os.environ["TWIN"]),Path(os.environ["DTH"])/"common-seals.json",extents,checked_read)


def certify():
    cg,idle=admit()
    p=Path(os.environ["RT"])/"quality/result.json"
    assert sha256_file(p)==HIGH
    ref=json.loads(p.read_bytes())["tensors"]
    b=bank()
    verified=[]
    work=t.empty((4096,14336),device="cuda")
    for n,(wire,shape,heads) in sorted(b.spec.items()):
        if wire not in b.rows:continue
        need=int(np.prod(shape))
        value=b.tensor(n,work if len(shape)==2 and need<=work.numel() else None)
        x=value.cpu().numpy()
        if heads:
            x=x[np.argsort(hf_row_order(shape[0],heads))]
        pin=sha256(x).hexdigest()
        assert ref[n]==[wire,b.rows[wire][3],need,pin],(n,pin,ref[n])
        del value,x
        verified.append(n)
    assert len(verified)==b.calls==227 and b.paid==2253774848
    b.close()
    return dict(scope=cg.name,gpu=GPU,idle=idle,checks=verified,payload=b.paid,host=int((cg/"memory.peak").read_text()),
                reserved=t.cuda.max_memory_reserved(),guest=read_bytes(),limit=LIMIT,envelope=bounds(cg),events=(cg/"memory.events").read_text())


if __name__=="__main__":
    if not __debug__:raise RuntimeError("evidence requires assertions")
    with gpu_lock(GPU),t.inference_mode():
        result=certify()
    with open("cert.json","x") as f:json.dump(result,f,sort_keys=True)
    print(len(result["checks"]),result["host"],result["reserved"],flush=True)
