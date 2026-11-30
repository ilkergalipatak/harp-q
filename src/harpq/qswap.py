"""Fixed-Mistral budget trade. No SSD- or throughput-level inference."""
from math import log
import numpy as np
from .anchor_packets import frame_size,paired_gate
from .qlang import PINS as PREVIOUS

SEAL="2ae30833e00cc7025efd187d4c295c8625d496ab79098c1a1869b0d6e1e6cccb"
PINS=dict(replay=PREVIOUS["replay"],fit="697b2c139e367fcb5f4dbf077f213ee2046595878fd685a1c0e18dad334300e8",
          wiki="f981693215a69f4df0237537416da88b61c682e2495b6b310f83885b138ae84e",
          play="d21ffb6b9bed8a5921e3b93a69e92bc63153ec5f3f53da550b0937b16ec1b3d5")
MAP="36cb68cd0e5b849b24503aba707ed2686b3b42f22c89f5bd93c6b9e25c1c0db8"
ARMS=("old","static_swap","swap","old_static")


def bill(pages,layers):
    if type(pages)!=int or type(layers)!=int or not 0<=pages<=3584 or not 0<=layers<=32:
        raise ValueError("invalid packet plan")
    return 32*pages*4096+layers*32*frame_size(14336,3)


def choose_layers(control,probes,*,count=4):
    base=np.asarray(control,dtype="f8");arms=np.asarray(probes,dtype="f8")
    if type(count)!=int or count not in (4,8) or base.shape!=(32,) or arms.shape!=(32,32) or not np.isfinite(base).all() or not np.isfinite(arms).all():
        raise ValueError("expected all 32 single-layer probes on the same 32 calibration windows")
    return np.sort(np.argsort((arms-base).mean(1),kind="stable")[:count]).tolist()

def screen20_decision(windows):
    if set(windows)!={"original","few4","few8","fixed8"}:raise ValueError("incomplete calibration arms")
    w={k:np.asarray(v,dtype="f8") for k,v in windows.items()}
    if any(v.shape!=(32,) or not np.isfinite(v).all() or v.min()<0 for v in w.values()):
        raise ValueError("expected 32 finite paired training losses")
    means={k:float(v.mean()) for k,v in w.items()};better=int(np.sum(w["few8"]<w["original"]))
    return dict(mean_nll=means,ppl={k:float(np.exp(v)) for k,v in means.items()},better=better,
                advance=better>16 and means["few8"]<min(means["original"],means["fixed8"]))


def decision(windows):
    if set(windows)!={*ARMS,"external"}:raise ValueError("incomplete equal-byte comparison")
    paired={k:paired_gate(windows["swap"],v) for k,v in windows.items() if k!="swap"}
    return dict(nll={k:float(np.mean(v)) for k,v in windows.items()},
                ppl={k:float(np.exp(np.mean(v))) for k,v in windows.items()},paired=paired,
                passed=bool(paired["external"]["upper95"]<=log(1.01) and
                            all(paired[k]["upper95"]<0 for k in ("old","old_static","static_swap"))))


def match_logits(reference,actual):
    if any(v.shape!=(6,32000) or v.dtype!=np.float32 or not np.isfinite(v).all() for v in (reference,actual)):
        raise ValueError("six complete finite FP32 vocabulary vectors required")
    delta=np.abs(reference.astype("f8")-actual)
    if (not np.array_equal(reference.argmax(1),actual.argmax(1)) or delta.max()>.003 or
        np.any(np.linalg.norm(delta,axis=1)>1e-4*np.linalg.norm(reference,axis=1))):
        raise ValueError("physical output differs from its independent dense witness")
    return float(delta.max())


def capacity(tokens,excluded,width=65,guard=64):
    """Exact interval-only capacity; ignoring duplicate text makes this an upper bound."""
    if tokens<0 or width<1 or guard<0:raise ValueError("invalid sampling geometry")
    pos=total=0
    for lo,hi in sorted(excluded):
        if not 0<=lo<hi<=tokens:raise ValueError("bad exclusion")
        end=max(0,lo-guard)
        if end>pos:total+=(end-pos+guard)//(width+guard)
        pos=max(pos,min(tokens,hi+guard))
    return total+(tokens-pos+guard)//(width+guard)
