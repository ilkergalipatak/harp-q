"""Granite expert-only study using the existing HQRA0001 group-128 format."""
from contextlib import ExitStack
from hashlib import sha256
import numpy as np
from .anchor_packets import encode_stripe, frame, frame_size, length
from .integrity import crc32c

BF16_INDEX = "95ee14710c3312e3a14d47b6212bd242404340e108bdcac3f0f63a54165bab8e"
CRC_LIB = "5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c"


def name_for(layer,expert,part):
    if layer not in range(24) or expert not in range(32) or part not in ("input","output"):
        raise ValueError("invalid expert identity")
    return f"l{layer:02}_e{expert:02}_{part}"


def dense_weight(w, depth):
    """Direct numerical oracle from original weights, no serialized packet operations."""
    a=np.asarray(w,dtype="f4")
    if depth not in (1,2,3,4) or a.ndim!=2 or a.shape[1]%128:
        raise ValueError("invalid dense depth/shape")
    groups=np.ascontiguousarray(a).reshape(-1,128)
    scale=(abs(groups).max(1,keepdims=True)/7).astype("f2").astype("f4")
    g=abs(groups)/np.where(scale!=0,scale,1)
    q=np.rint(g).clip(0,7)
    if depth==1:q=4*(q//4)+1
    for factor in (4,16)[:max(0,depth-2)]:
        q=q+np.rint((g-q)*factor).clip(-2,1)/factor
    return (np.copysign(scale,groups)*q).reshape(a.shape)


def write_matrix(root,name,w,checksum=crc32c,*,encoder=encode_stripe,framer=frame):
    rows,cols=w.shape
    if min(rows,cols)<=0 or rows%128 or cols%128:
        raise ValueError("unaligned expert")
    hashes=[sha256() for _ in range(4)]
    with ExitStack() as stack:
        files=[stack.enter_context((root/f"{name}.{s}").open("xb")) for s in range(4)]
        for row in range(0,rows,128):
            parent=bytes(32)
            for s,body in enumerate(encoder(w[row:row+128])):
                blob=framer(name,row,cols,s,parent,body,checksum)
                files[s].write(blob);hashes[s].update(blob);parent=sha256(blob).digest()
        sizes=[f.tell() for f in files]
    return dict(shape=[rows,cols],sha=[h.hexdigest() for h in hashes],size=sizes)


def verify_traffic(routes,io,depth,n):
    if len(routes)!=24 or len(io)!=24 or depth not in (2,3) or n<1:
        raise ValueError("invalid full-model trace")
    totals=np.zeros((n,2),dtype="i8")
    for live,pair in zip(routes,io,strict=True):
        if len(live)!=n or len(pair)!=2:raise ValueError("incomplete trace")
        for cols,proj in zip((1024,512),pair,strict=True):
            framed=8*sum(frame_size(cols,s) for s in range(depth))
            compact=8*sum(length(cols,s) for s in range(depth))
            for t,(ids,actual) in enumerate(zip(live,proj,strict=True)):
                if (len(ids)!=8 or sorted(set(ids))!=ids or min(ids)<0 or max(ids)>=32 or
                        actual!=[[e,depth,framed,compact] for e in ids]):
                    raise ValueError("non-selected expert or incorrect packet accounting")
                totals[t]+=np.sum(np.asarray(actual)[:,2:],axis=0)
    if not np.all(totals==totals[0]):raise ValueError("variable fixed-depth traffic")
    return totals[0].tolist()


def quality_delta(a,b,windows=128,*,positions=64):
    a,b=(np.asarray(v,dtype="f8") for v in (a,b))
    if positions not in (63,64) or windows not in (64,128) or a.shape!=(windows,positions) or a.shape!=b.shape or not np.isfinite([a,b]).all():
        raise ValueError("bad loss panel")
    delta=(a-b).mean(1);blocks=delta.reshape(-1,4).mean(1)
    draws=np.random.default_rng(620414).integers(0,len(blocks),(5000,len(blocks)))
    upper=float(np.exp(np.quantile(blocks[draws].mean(1),.95)))
    return dict(ratio=float(np.exp(delta.mean())),upper95_ratio=upper,pass_1pct=upper<=1.01,
                window_wins=int((delta<0).sum()))
