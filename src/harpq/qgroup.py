"""Fixed-capacity, integer coactivation partition and lossless HQRA row layout."""
import numpy as np
from .anchor_packets import HDR, frame_size

PINS = dict(fit="84a4369fd948084b4f69fc294e92d737351104ee106211351f4ef81900bdffeb",
            wiki="f9c844ee2e73e77cd83a64c38c1b6f3aea6e2562c83a33cbe962417bf58df514",
            play="fb2f17a7bdf74696b0d961126d994627b87d9371fc4ee375c95064f8e6dae5b9")
SEAL = "b85f890aa9d69489f1c4bf2f224b8ab86bfddc36acab7b44ade9526b6fbf3f7d"


def page_budget(width):
    """Hypothetical independently framed up residual; leave the W4 parent intact."""
    if type(width)!=int or width not in (1,2,4,8,16,32,64,128):
        raise ValueError("width must divide one 128-row stripe")
    size=((HDR.size+width*(4096//4)+4095)//4096)*4096
    return size,28*frame_size(4096,2)//size


def channel_order(signature, width=128):
    s = np.asarray(signature)
    if (s.ndim != 2 or not s.size or s.dtype != np.uint8 or len(s)>65535 or
            s.shape[1]>128 or s.max()>16 or width<=0 or len(s)%width):
        raise ValueError("expected bag-of-16 counts and whole stripes")
    s = s.astype(np.int64)
    def split(ids):
        n = len(ids)
        if n == width:
            return np.sort(ids)
        x = s[ids]
        d = n*x-x.sum(axis=0)
        a = x[np.argmax(np.einsum("ij,ij->i",d,d))]
        d = x-a
        b = x[np.argmax(np.einsum("ij,ij->i",d,d))]
        ix = ids[np.lexsort((ids, x@(b-a)))]
        mid = (n//width//2)*width
        return np.concatenate((split(np.sort(ix[:mid])),split(np.sort(ix[mid:]))))
    return split(np.arange(len(s))).astype("<u2")


def reorder_chunks(src, cols, perm):
    """Move existing row codes and scales; no dequantization or re-rounding."""
    p = np.asarray(perm)
    if (not src or not 1<=len(src[0])<=4 or any(len(b)!=len(src[0]) for b in src)
            or p.dtype.kind not in "iu" or p.ndim!=1 or len(p)!=128*len(src) or
            not np.array_equal(np.sort(p),np.arange(len(p)))):
        raise ValueError("expected uniform contiguous prefixes and a row permutation")
    def parts(stage,start,stop):
        arr=np.concatenate([np.frombuffer(b[stage][start:stop],dtype="u1").reshape(128,-1) for b in src])
        return arr[p].reshape(len(src),128,-1)
    scales=parts(0,0,2*cols)
    codes=[parts(i,2*cols if i==0 else 0,None) for i in range(len(src[0]))]
    return [tuple((scales[j].tobytes() if i==0 else b"")+codes[i][j].tobytes() for i in range(len(codes)))
            for j in range(len(src))]


def gains(arms):
    """Columns per window: hidden total/recovered; projected total/remaining."""
    hidden,down={},{}
    base=None
    for k,rows in arms.items():
        a=np.asarray(rows,dtype="f8")
        if (a.ndim!=2 or a.shape[1]!=4 or not a.size or not np.isfinite(a).all() or
                np.min(a)<0 or np.any(a[:,1]>a[:,0]*(1+1e-12)) or min(a.sum(0)[[0,2]])<=0):
            raise ValueError("invalid window ledger")
        if base is None: base=a[:,[0,2]]
        elif not np.array_equal(base,a[:,[0,2]]): raise ValueError("unpaired windows")
        total,got,den,res=a.sum(axis=0)
        hidden[k]=float(got/total);down[k]=float(1-res/den)
    if hidden["oracle"]+1e-10<max(hidden["causal"],hidden["static"]):
        raise ValueError("oracle violated")
    passed=(hidden["causal"]>=.50 and hidden["causal"]-hidden["static"]>=.10
            and down["causal"]>=.30 and down["causal"]>down["static"])
    return dict(hidden=hidden, down=down, passed=passed)
