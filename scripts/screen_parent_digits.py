"""Reproduce the two weights-only parent studies from an existing pinned GGUF.

  scan GGUF BANK STRIDE_BITS NEW_OUT
  fit SCAN_DIRECTORY
  audit STUDY BANK STRIDE_BITS

The audit consumes only the on-host measured summaries (including the
GPU FP32 replay) and refits the dictionaries without reading any texts.
No weights, per-model tables or sufficient statistics belong in Git.
"""
import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np

from harpq.integrity import sha256_file as H
from harpq.native_digit_partition import affine_bucket, lookup, solve
from harpq.parent_histogram import cell_ids, errors, fit
from harpq.recoverable_pairs import PLAN_SHA

SOURCE = "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
MANIFEST = "142c258be1685566ad3aec91564512a775f212a294cfee865819b2d749e7eb3c"
CAP = 1673914919


def require(value, message):
    if not value:
        raise ValueError(message)


def inputs(bank, mask):
    require(H(bank/"manifest.json")==MANIFEST and H(mask)==PLAN_SHA["stride"],"different bank or plan")
    files = json.loads((bank/"manifest.json").read_bytes())["files"]
    require(H(bank/"centers.f32")==files["centers.f32"][1],"different baseline")
    return np.unpackbits(np.fromfile(mask,"u1"),bitorder="little").reshape(32,112)


def scan(source, bank, mask, out):
    import gguf
    from gguf.quants import Q4_K
    paid = inputs(bank,mask)
    require(H(source)==SOURCE,"unexpected source")
    ts = {t.name:t for t in gguf.GGUFReader(str(source)).tensors}
    out.mkdir(mode=0o700)
    (out/"native").mkdir(mode=0o700)
    a,b = np.zeros((32,2,3,384)),np.zeros((32,2,3,8,16))
    counts = np.zeros((32,3),"i8")
    for i in range(32):
        for r,role in enumerate(("gate","up")):
            t = ts[f"blk.{i}.ffn_{role}.weight"]
            require(t.tensor_type.name=="Q4_K" and t.data.shape==(14336,2304),"wrong tensor")
            for j in range(112):
                z = t.data[128*j:128*(j+1)].reshape(-1,144)
                sc,mn = Q4_K.get_scale_min(z[:,4:16])
                step = (z[:,:2].copy().view("<f2").astype("f4")*sc).ravel()
                offset = (z[:,2:4].copy().view("<f2").astype("f4")*mn).ravel()
                q = ((z[:,16:].reshape(-1,4,1,32)>>np.array([0,4],"u1").reshape(1,1,2,1))&15).reshape(-1,32)
                if j==1:
                    require(np.array_equal(step[:,None]*q-offset[:,None],
                                           Q4_K.dequantize_blocks(z).reshape(-1,32)),"vendor mismatch")
                prices = np.repeat(step.astype("f8")**2,32)
                cells = cell_ids(q>>2).astype("i2")*4+(q&3)
                h1 = np.bincount(cells.ravel(),weights=prices,minlength=384)
                h2 = np.bincount((16*affine_bucket(step,offset)[:,None]+q).ravel(),
                                 weights=prices,minlength=128).reshape(8,16)
                for p in ([1,2] if j%2 and not paid[i,j] else [j%2]):
                    a[i,r,p] += h1
                    b[i,r,p] += h2
                    counts[i,p] += int(r==0)
    np.save(out/"moments.npy",a.reshape(32,2,3,4,8,3,4))
    np.save(out/"counts.npy",counts)
    np.save(out/"native/native.npy",b)
    np.save(out/"native/population.npy",np.broadcast_to(counts[:,None,:]*(128*4096),(32,2,3)))


def price_catalog(path, magic, parts, payload):
    data = path.read_bytes()
    header = struct.Struct("<8s"+str(len(parts))+"I")
    require(header.unpack_from(data)==(magic,*map(len,parts)),"metadata directory mismatch")
    offset = header.size
    for part in parts:
        require(data[offset:offset+len(part)]==part,"metadata content mismatch")
        offset += len(part)
    require(len(data)==(offset+4095)//4096*4096 and not any(data[offset:]),"invalid padding")
    return payload+372736+len(data)


def fit_tables(path):
    """Materialize the fit from a fresh scan; the held optimum is diagnostic only."""
    def save_new(p, data):
        with p.open("xb") as f:
            f.write(data)
    moments = np.load(path/"moments.npy")
    table, _ = fit(moments[:,:,0])
    save_new(path/"table.f16", table.tobytes())
    native = path/"native"
    weights = np.load(native/"native.npy")
    for name, split in (("fit",0),("oracle",2)):
        groups = np.empty((32,2,8,4,4),"u1")
        means = np.empty((32,2,8,4),"<f2")
        for layer,role,ctx in np.ndindex(32,2,8):
            idx = (layer,role,ctx)
            groups[idx],means[idx] = solve(weights[layer,role,split,ctx])
        pairs = groups.reshape(32,2,8,8,2)
        save_new(native/(name+".lut"), (pairs[...,0] | (pairs[...,1]<<4)).tobytes())
        save_new(native/(name+".f16"), means.tobytes())


def audit(path,bank,mask):
    inputs(bank,mask)
    read = lambda p: json.loads(p.read_bytes())
    rec = read(path/"screen.json")
    ng = path/"native"
    nr = read(ng/"result.json")
    a = np.load(path/"moments.npy")
    y = np.load(ng/"native.npy")
    require(a.shape==(32,2,3,4,8,3,4) and y.shape==(32,2,3,8,16) and
            np.allclose(a.sum((-4,-3,-2,-1)),y.sum((-2,-1)),rtol=2e-11,atol=1e-12),"scan mismatch")
    tab,plain = fit(a[:,:,0])
    old = np.fromfile(bank/"centers.f32","<f4").reshape(32,2,4)
    stored = (path/"table.f16").read_bytes()
    require(tab.tobytes()==stored and H(path/"table.f16")==rec["table"],"different fit")
    common = [(bank/"manifest.json").read_bytes(),(bank/"centers.f32").read_bytes(),mask.read_bytes()]
    desc = (path/"decoder.json").read_bytes()
    # Different zlib implementations may emit different but equivalent streams.
    raw = (path/"catalog.bin").read_bytes()
    zlen = struct.unpack_from("<8s5I",raw)[-1]
    start = struct.calcsize("<8s5I")+sum(map(len,common))+len(desc)
    packed = raw[start:start+zlen]
    require(zlib.decompress(packed)==stored,"corrupt compressed table")
    aligned = price_catalog(path/"catalog.bin",b"HQPH0001",[*common,desc,packed],1673527296)
    require(aligned==rec["aligned"] and rec["logical"]==1673902091+len(desc)+len(stored),"incorrect bill")
    first = np.stack([[errors(a[:,:,p],k) for k in (old[...,None,None],plain[...,None,None],tab)]
                      for p in (1,2)])
    require(np.allclose(first,np.load(path/"errors.npy"),rtol=1e-12) and
            np.allclose(first[:,[0,2]],np.load(path/"gpu.npy"),rtol=1e-6,atol=0),"FP32 or moment SSE mismatch")
    digits = np.arange(16)
    pred = [4*(digits//4)+old[:,:,None,digits//4]]
    dst = np.empty((32,2,8,16))
    for name,p in (("fit",0),("oracle",2)):
        lut = np.fromfile(ng/(name+".lut"),"u1")
        inv = np.stack((lut&15,lut>>4),axis=-1).reshape(32,2,8,4,4)
        rounded = np.fromfile(ng/(name+".f16"),"<f2").reshape(32,2,8,4)
        for idx in np.ndindex(32,2,8):
            groups,c = solve(y[idx[0],idx[1],p,idx[2]])
            require(np.array_equal(groups,inv[idx]) and np.array_equal(c,rounded[idx]),"different optimum")
            dst[idx] = c[lookup(groups)//4]
        if p==0:
            hh = y[:,:,0].reshape(32,2,8,4,4)
            dq = digits.reshape(4,4)
            nn = hh.sum(-1)
            fixed = np.divide((hh*dq).sum(-1),nn,out=np.broadcast_to(dq.mean(-1),nn.shape).copy(),where=nn>0)
            pred.append(fixed.astype("<f2")[...,digits//4])
        pred.append(dst.copy())
    second = np.stack([[(y[:,:,p]*(digits-k.astype("f8"))**2).sum((-2,-1)) for k in pred] for p in (1,2)])
    require(np.allclose(second,np.load(ng/"errors.npy"),rtol=1e-11),"native partition SSE mismatch")
    parts = [*common,*[(ng/k).read_bytes() for k in ("desc.json","fit.lut","fit.f16")]]
    require(price_catalog(ng/"catalog.bin",b"HQNP0001",parts,1673527296)==nr["aligned"] and
            nr["logical"]==1673902091+sum(map(len,parts[3:])),"incorrect partition bill")
    for grid,report in ((first,rec),(second,nr)):
        gain = 100*(1-grid.sum(2)[:,2:3]/grid.sum(2)[:,:2])
        wins = (grid[:,2:3]<grid[:,:2]).sum(2)
        vote = (gain[1]>=5).all() and (wins[1]>=24).all() and max(report["logical"],report["aligned"])<=CAP
        require(np.allclose(gain,report["gain"],atol=1e-8) and np.array_equal(wins,report["wins"]) and
                bool(vote)==report["passed"],"wrong gate")
    return {"histogram_pass":rec["passed"],"native_partition_pass":nr["passed"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True,dest="mode")
    for mode, keys in (("scan",("source","bank","mask","out")),("fit",("study",)),
                       ("audit",("study","bank","mask"))):
        p = sub.add_parser(mode)
        for k in keys:
            p.add_argument(k,type=Path)
    args = parser.parse_args()
    if args.mode=="scan":
        scan(args.source,args.bank,args.mask,args.out)
    elif args.mode=="fit":
        fit_tables(args.study)
    else:
        print(json.dumps(audit(args.study,args.bank,args.mask)))
