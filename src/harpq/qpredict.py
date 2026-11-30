"""Research-only input-conditioned, fixed-rank residual page selector."""
import json
import numpy as np
from .qgroup import PINS as OLD, SEAL, page_budget
from .lazy_experts import bound_bytes
from .integrity import sha256_file

PANEL_SEAL="61ec34488876c26d13c49c89d5c920d39e36581b74def283f3e684720e0e990d"
PINS=dict(fit="9a914bc301df236306ece2dc81111a9f0c566f15b81bbb465ecde1c13878f429",
          wiki="6b48a438bee0adf1c3d7454d9d6ea75404ea900c5067e64bbf22136fcb606a4a",
          play="6d6b03a64239c6c22ed4920ce60aef7267d45d9809d5e0157ee5f96b48a6a940")


def add_prior(root,spans,seen,*,pin=SEAL,pins=OLD):
    if root is None:
        raise ValueError("the preceding panels must be excluded")
    prior=json.loads(bound_bytes(root/"seal.json",pin,65536))["panels"]
    for key,pin in pins.items():
        path=root/(key+".npy")
        if prior[key]["file"]!=pin or sha256_file(path)!=pin:
            raise ValueError("wrong prior panel")
        seen.append(np.load(path,allow_pickle=False))
        spans[key].extend((s,s+65) for s in prior[key]["starts"])


def price(inputs,outputs,rank):
    if min(inputs,outputs,rank)<=0 or rank>min(inputs,outputs):
        raise ValueError("invalid projection")
    nbytes=2*rank*(inputs+outputs)+4*(outputs+1)
    frame,warm=page_budget(2)
    cold=warm-(nbytes+frame-1)//frame
    if cold<0:raise ValueError("predictor exceeds byte envelope")
    return nbytes,cold,warm


def page_runs(ids,pages=7168):
    """Ideal contiguous I/O extents in page-ID order, not physical I/O timings."""
    a=np.asarray(ids)
    if a.ndim!=3 or a.dtype.kind not in "iu" or not a.size or a.min()<0 or a.max()>=pages:
        raise ValueError("invalid page inventory")
    diff=np.diff(np.sort(a,axis=-1),axis=-1)
    if not diff.all():raise ValueError("duplicate page")
    extents=a.shape[0]*a.shape[1]+np.count_nonzero(diff!=1)
    reused=0
    for seq in a:
        mask=np.zeros((len(seq),pages),dtype=bool)
        np.put_along_axis(mask,seq.astype(np.int64),True,axis=1)
        reused+=np.count_nonzero(mask[1:] & mask[:-1])
    return dict(pages=a.size,extents=int(extents),adjacent_pairs=a.shape[0]*(a.shape[1]-1),reused=int(reused))


def pca_rows(x,rank):
    """Uncentered calibration PCs; sign chosen by largest absolute loading."""
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or rank<=0 or rank>min(x.shape) or not np.isfinite(x).all():
        raise ValueError("invalid PCA input")
    vals,vec=np.linalg.eigh(x@x.T)
    if vals[-rank]<=np.finfo("f8").eps*vals[-1]*max(x.shape):
        raise ValueError("calibration rank deficient")
    v=(vec[:,-rank:][:,::-1].T@x)/np.sqrt(vals[-rank:][::-1,None])
    sign=np.sign(v[np.arange(rank),np.abs(v).argmax(1)])
    return np.ascontiguousarray(v*sign[:,None],dtype="<f2")


def summarize(arms):
    if set(arms)!={"static","gate","moment","predict","cold","oracle"}:
        raise ValueError("missing matched arm")
    hidden,down={},{}
    common=np.asarray(arms["gate"])[:,[0,2]]
    for k,r in arms.items():
        v=np.array(r,dtype="f8")
        if (v.ndim!=2 or v.shape[1]!=4 or not np.isfinite(v).all() or v.min()<0
                or not np.array_equal(v[:,[0,2]],common) or (v[:,[0,2]]<=0).any()
                or (v[:,1]>v[:,0]*(1+1e-12)).any()):
            raise ValueError("not matched energies")
        den,got,post,remaining=v.sum(0)
        hidden[k]=float(got/den);down[k]=float(1-remaining/post)
    if max(hidden.values())>hidden["oracle"]+1e-10:
        raise ValueError("not an oracle")
    def passes(k):
        return (hidden[k]>=.50 and hidden[k]-hidden["static"]>=.10 and hidden[k]-hidden["gate"]>=.03
                and down[k]>=.30 and down[k]>down["static"])
    return dict(hidden=hidden,down=down,pass_warm=passes("predict"),pass_cold=passes("cold"))
