"""Two disjoint WSL processes: paid-prefix scores first, privileged error measurement second."""
from hashlib import sha256
import json
import mmap
import os
from pathlib import Path
import struct
import sys

import numpy as np
import torch as t
from budget_scope import cgroup
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask
from middle_purchase import pick
from recoverable_gpu_decode import digits

GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
CENSUS = "19c4033aa9f5cc26dfb065e00972014fc08e7ea3115210e2d9174c725689eab0"
ACT = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"
CAT = "c31c324ed20ecf10a811660877137b8f0f0cc25afbdfa52c65369b394f22da78"
GG = "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
SIZE = (2621440, 1114112, 983040)


def pinned(path, pin):
    value = path.read_bytes()
    if sha256(value).hexdigest() != pin:
        raise ValueError(f"wrong identity for {path.name}")
    return value


def write_json(name, value):
    with open(name, "x") as f:
        print(json.dumps(value, sort_keys=True, allow_nan=False), file=f)


def write_array(name, value):
    with open(name, "xb") as f:
        np.save(f, value, allow_pickle=False)


def calibration(p):
    raw = pinned(p/"catalog.bin", CAT)
    magic, n, c, l = struct.unpack_from("<8sIII", raw)
    assert magic == b"HQLAN001" and (c,l) == (1024,5120)
    centers = np.frombuffer(raw, "<f4", 256, 20+n).reshape(32,2,4)
    bits = np.unpackbits(np.frombuffer(raw,"u1",l,20+n+c),bitorder="little")
    lanes = (bits.reshape(-1,5) @ (1 << np.arange(5,dtype="u1"))).reshape(32,128,2)
    flag = np.zeros((32,128,32), bool)
    np.put_along_axis(flag, lanes.astype("intp"), True, axis=2)
    assert (flag.sum(2)==2).all() and np.isfinite(centers).all()
    return centers, flag.reshape(32,4096)


class Source:
    def __init__(self, rows, oracle):
        b, p = (Path(os.environ[k]) for k in ("B","P"))
        self.oracle, self.rows = oracle, rows
        paths = [b/"base.pack", p/"mid.pack"] + ([p/"tail.pack"] if oracle else [])
        self.fd = [os.open(f, os.O_RDONLY | os.O_DIRECT | os.O_NOFOLLOW) for f in paths]
        self.buf = mmap.mmap(-1, max(SIZE))
        self.log = []

    def get(self, k, stage):
        if not self.oracle and (stage == 2 or (k//14 % 2 and stage == 1)):
            raise ValueError("unpaid stage requested by predictor")
        n = SIZE[stage]
        with memoryview(self.buf)[:n] as v:
            assert os.preadv(self.fd[stage], [v], k*n) == n
            assert sha256(v).hexdigest() == self.rows[k]["raw"][stage]
            self.log.append((k,stage,n))
            return t.frombuffer(v, dtype=t.uint8).cuda()

    def close(self):
        for fd in self.fd: os.close(fd)
        self.buf.close()


def expand(p, mu, flags, mid=None, tail=None):
    source = p.reshape(16,163840)
    hi = digits(source[:,32768:])
    if mid is None:
        assert tail is None
        q=4*hi + mu.repeat(8,1).gather(1,hi.long())
    else:
        mid=mid.reshape(16,69632)
        shifts=t.arange(8,device=p.device,dtype=t.uint8)
        unpack=lambda v: ((v[...,None]>>shifts)&1).reshape(16,128,-1)
        q=(4*hi.reshape(16,128,4096)+2*unpack(mid[:,:65536])).float()
        q[:,:,flags]+=unpack(mid[:,65536:])
        q[:,:,~flags]+=(.5 if tail is None else unpack(tail.reshape(16,61440)))
    q=q.reshape(-1,8,32)
    meta = source[:,:32768].reshape(-1,16)
    a,b,c = meta[:,4:8],meta[:,8:12],meta[:,12:16]
    s=t.cat((a&63,(c&15)|((a>>2)&48)),1)
    m=t.cat((b&63,(c>>4)|((b>>2)&48)),1)
    step=meta[:,:2].contiguous().view(t.float16).float()*s
    off=meta[:,2:4].contiguous().view(t.float16).float()*m
    return (step[:,:,None]*q-off[:,:,None]).reshape(16,128,4096)


def product(x, w):
    g,u = w.reshape(8,2,128,4096).transpose(0,1).reshape(2,1024,4096)
    return t.nn.functional.silu(x @ g.T) * (x @ u.T)


def native_check(ts, layer, low, high, cent, flags):
    # Independent native-field calculation on both first role stripes of each layer.
    from gguf.quants import Q4_K
    for r,name in enumerate(("gate","up")):
        raw = ts[f"blk.{layer}.ffn_{name}.weight"].data[:128].reshape(-1,144)
        q = raw[:,16:].reshape(-1,4,1,32)
        q = ((q >> np.array([0,4],"u1").reshape(1,1,2,1)) & 15).reshape(128,4096)
        mid = np.where(flags, q, (q&14).astype("f4")+.5)
        parent = (q&12).astype("f4")+cent[r][q>>2]
        scale,mins = Q4_K.get_scale_min(raw[:,4:16])
        a=raw[:,:2].copy().view("<f2").astype("f4")*scale
        b=raw[:,2:4].copy().view("<f2").astype("f4")*mins
        for got, code in ((low, parent if layer%2 else mid), (high, mid if layer%2 else q)):
            want=(a[:,:,None]*code.reshape(-1,8,32)-b[:,:,None]).reshape(128,4096)
            np.testing.assert_array_equal(got[r].cpu().numpy(), want)


def run(mode):
    oracle = mode == "error"
    assert mode in ("policy","error") and os.environ["CUDA_VISIBLE_DEVICES"] == GPU
    cg=cgroup(4); idle=check_idle(GPU); verify_cuda_mask(GPU)
    t.cuda.set_per_process_memory_fraction((8<<30)/t.cuda.get_device_properties(0).total_memory)
    t.use_deterministic_algorithms(True); t.backends.cuda.matmul.allow_tf32=False
    a=Path(os.environ["A"]); acts=json.loads(pinned(a/"result.json",ACT))["acts"]
    cent,flag=calibration(Path(os.environ["P"]))
    rows=json.loads(pinned(Path("../census.json"),CENSUS))["records"]
    assert [r["k"] for r in rows]==list(range(448))
    store=Source(rows,oracle); ts=None; policy=None
    if oracle:
        import gguf
        policy=json.loads(pinned(Path("policy.json"),os.environ["POLICY_PIN"]))
        assert digest(Path("scores.npy"))==policy["scores"] and digest(Path("choices.npy"))==policy["choices"]
        frozen=np.load("scores.npy",allow_pickle=False)
        assert np.array_equal(pick(frozen,7),np.load("choices.npy",allow_pickle=False))
        g=Path(os.environ["G"]); assert digest(g)==GG
        ts={v.name:v for v in gguf.GGUFReader(str(g)).tensors}
    result=np.empty((32,2048,14),dtype="<f8")
    try:
        for i in range(32):
            path=a/f"{i:02}.bf16"
            assert digest(path)==acts[i] and path.stat().st_size==2048*4096*2
            x=t.from_numpy(np.fromfile(path,"<u2").reshape(2048,4096)).cuda().view(t.bfloat16).float()
            fl=t.from_numpy(flag[i]).cuda(); mu=t.from_numpy(cent[i].copy()).cuda()
            for j in range(14):
                k=14*i+j; p=store.get(k,0); mid=None
                if not i%2: mid=store.get(k,1)
                low=expand(p,mu,fl,mid)
                prod=product(x,low)
                value=prod.double().square().sum(1).cpu().numpy()
                if oracle:
                    np.testing.assert_array_equal(value,frozen[i,:,j])
                    high=(expand(p,mu,fl,store.get(k,1)) if i%2 else expand(p,mu,fl,mid,store.get(k,2)))
                    if j==0: native_check(ts,i,low,high,cent[i],flag[i])
                    value=(product(x,high).double()-prod.double()).square().sum(1).cpu().numpy()
                result[i,:,j]=value
            print("verified layer",i,flush=True)
    finally:
        store.close()
    assert np.isfinite(result).all() and (result>=0).all()
    wanted=[(k,s,SIZE[s]) for k in range(448) for s in
            range((2 if k//14%2 else 3) if oracle else (1 if k//14%2 else 2))]
    assert store.log==wanted
    record=dict(gpu=GPU,idle=idle,scope=cg.name,cuda_runtime=t.version.cuda,
                allocated_peak=t.cuda.max_memory_allocated(),host_peak=int((cg/"memory.peak").read_text()),
                events=(cg/"memory.events").read_text(),catalog=CAT,acts=ACT,census=CENSUS,
                stage_reads=[sum(s==n for _,s,_ in wanted) for n in range(3)],
                direct_bytes=sum(v for _,_,v in wanted),native_stripe_endpoint_checks=128 if oracle else 0)
    if oracle:
        write_array("errors.npy",result);record.update(errors=digest(Path("errors.npy")),policy=os.environ["POLICY_PIN"])
    else:
        write_array("scores.npy",result);write_array("choices.npy",pick(result,7))
        record.update(scores=digest(Path("scores.npy")),choices=digest(Path("choices.npy")))
    write_json(mode+".json",record)


if __name__ == "__main__":
    if not __debug__: raise RuntimeError("evidence requires checks")
    with gpu_lock(GPU), t.inference_mode(): run(sys.argv[1])
