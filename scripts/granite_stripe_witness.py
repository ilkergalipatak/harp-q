"""Offline receipt/oracle, or isolated selected-range execution; never writes the source bank."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from harpq.granite_rtn_anchor import Stage, _digest, decode
from harpq.granite_rtn_wire import frame_size, length, unframe
from harpq.granite_stripe_fetch import PARTS, fetch_suffix, open_index, read_stage
from granite_rtn_stream import MANIFEST, device_weight

WANT = (0, 2, 5, 7)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def render(weights):
    x = ((torch.arange(3*1024, device="cuda").reshape(3, 1024)%31-15)/16).bfloat16()
    a,b = F.linear(x, weights[0]).chunk(2, dim=-1)
    y = F.linear(F.silu(a)*b, weights[1])
    need(torch.isfinite(y).all().item(), "non-finite expert output")
    return [sha256(t.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
            for t in [*weights, y]]


def offline(bank, pins_file):
    manifest = (bank/"manifest.json").read_bytes()
    need(sha256(manifest).hexdigest()==MANIFEST, "wrong publisher-derived manifest")
    meta = json.loads(manifest)["matrices"]
    index = bytearray(2048)
    endpoints = []
    scan = 0
    for side,(name,cols) in enumerate(PARTS):
        chains = [[] for _ in range(8)]
        frame_parents = [bytes(32)]*8
        for s in range(4):
            raw = (bank/"pack"/f"{name}.{s}").read_bytes()
            f = frame_size(cols,s)
            need(len(raw)==f*8 and sha256(raw).hexdigest()==meta[name]["sha"][s], "stage identity")
            scan += len(raw)
            for r,chain in enumerate(chains):
                blob = raw[r*f:(r+1)*f]
                body = unframe(blob,name,128*r,cols,s,frame_parents[r])
                digest = sha256(blob).digest()
                i = ((side*8+r)*4+s)*32
                index[i:i+32] = frame_parents[r] = digest
                parent = chain[-1].digest if chain else bytes(32)
                chain.append(Stage(s,parent,body,_digest(cols,s,parent,body)))
        endpoints.append([(decode(c[:3],cols),decode(c,cols)) for c in chains])
    with pins_file.open("xb") as f:
        f.write(index)
    ref = {}
    for mode in ("intact","gap","base"):
        mats = []
        for side,rows in enumerate(endpoints):
            w = np.concatenate([pair[int(mode!="base" and r in WANT and
                                not (mode=="gap" and side==0 and r==7))] for r,pair in enumerate(rows)])
            mats.append(torch.from_numpy(w).bfloat16().cuda())
        ref[mode] = render(mats)
    return dict(pin=sha256(index).hexdigest(), manifest=MANIFEST, offline_stage_bytes=scan, reference=ref)


def live(bank, out, pin, mode):
    pins = open_index(out/"stripe.idx",pin)
    weights, logs = [], []
    pack = bank/"pack"
    with TemporaryDirectory(dir=out) as scratch:
        for side,(name,cols) in enumerate(PARTS):
            layers = []
            base_reads = []
            for s in range(3):
                pieces,receipts = read_stage(pack/f"{name}.{s}",side,s,list(range(8)),pins)
                layers.append(pieces)
                base_reads.extend(receipts)
            raw = [torch.from_numpy(np.frombuffer(b"".join(p[r] for p in layers),np.uint8).copy()).cuda()
                   for r in range(8)]
            suffix = pack/f"{name}.3"
            if side==0 and mode in ("gap","corrupt"):
                target = Path(scratch)/suffix.name
                shutil.copyfile(suffix,target)
                with target.open("r+b") as f:
                    if mode=="gap":
                        f.truncate(7*frame_size(cols,3))
                    else:
                        f.seek(2*frame_size(cols,3)+160)
                        byte=f.read(1);f.seek(-1,os.SEEK_CUR);f.write(bytes([byte[0]^1]))
                suffix=target
            requested=[] if mode=="base" else list(WANT)
            pieces,receipts = fetch_suffix(suffix,side,requested,pins)
            rows=[r for r in requested if not (mode=="gap" and side==0 and r==7)]
            need(receipts==[(r*frame_size(cols,3),frame_size(cols,3)) for r in rows], "wrong actual reads")
            for r,body in pieces.items():
                raw[r]=torch.cat((raw[r],torch.from_numpy(np.frombuffer(body,np.uint8).copy()).cuda()))
            weights.append(torch.cat([device_weight(v[None],128,cols,3+int(r in pieces))[0]
                                      for r,v in enumerate(raw)]))
            logs.append(dict(side=name, rows=list(pieces), base_file=sum(n for _,n in base_reads),
                             base_h2d=8*sum(length(cols,s) for s in range(3)),
                             optional_ranges=receipts, optional_h2d=sum(map(len,pieces.values()))))
    return dict(hashes=render(weights), projections=logs,index_bytes=len(pins), gpu=torch.cuda.get_device_name(0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("build","intact","gap","corrupt","base"))
    p.add_argument("bank",type=Path);p.add_argument("out",type=Path);p.add_argument("pin",nargs="?")
    a=p.parse_args()
    need(os.environ.get("CUDA_VISIBLE_DEVICES")=="0" and torch.cuda.device_count()==1 and
         "RTX 4090" in torch.cuda.get_device_name(0),"single physical 4090 required")
    torch.backends.cuda.matmul.allow_tf32=False
    if a.mode=="build":
        result=offline(a.bank,a.out/"stripe.idx")
    elif a.mode=="corrupt":
        try:
            live(a.bank,a.out,a.pin,a.mode)
        except ValueError as exc:
            if str(exc)!="short or unauthenticated stripe": raise
            result={"selected_corruption_rejected":True}
        else: raise ValueError("accepted corrupt selected frame")
    else:
        result=live(a.bank,a.out,a.pin,a.mode)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
