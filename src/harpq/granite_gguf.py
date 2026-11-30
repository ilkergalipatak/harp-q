"""Independent Granite BF16 layout and cross-engine logit checks; no GGUF dependency."""
import numpy as np


def budget_record(log,admitted):
    def single(prefix):
        rows=[line.split()[1:] for line in log.splitlines() if line.startswith(prefix+" ")]
        if len(rows)!=1:raise ValueError("missing/duplicate "+prefix)
        return list(map(int,rows[0]))
    cap=640<<20
    if single("GXPROBE")!=[cap,400<<20,2]:raise ValueError("failed runtime/VMM probes")
    limit,peak,runtime,vmm,managed,denied=single("GXBUDGET")
    if (limit!=cap or not 0<=peak<=cap or managed!=0 or (admitted and
        (denied!=0 or min(peak,runtime+vmm)<408*(1<<20))) or (not admitted and denied<1)):
        raise ValueError("invalid model allocation accounting")
    return dict(cap=cap,peak=peak,runtime=runtime,vmm=vmm,managed=managed,denied=denied)


def inverse_rope(rows,heads):
    r=np.asarray(rows)
    if r.ndim!=2 or heads<1 or r.shape[0]%(2*heads):raise ValueError("invalid RoPE layout")
    return r.reshape(heads,-1,2,r.shape[1]).swapaxes(1,2).reshape(r.shape)


def bf16_bits(raw,kind):
    x=np.asarray(raw)
    if kind=="BF16" and x.dtype==np.uint8:return x.view("<u2")
    if kind!="F32" or x.dtype!=np.dtype("<f4"):raise ValueError("unexpected GGUF type")
    bits=x.view("<u4")
    if np.any(bits&65535):raise ValueError("not an exact BF16 promotion")
    return (bits>>16).astype("<u2")


def compare_scores(native,external):
    x,y=(np.asarray(z,dtype=np.float64) for z in (native,external))
    if x.shape!=y.shape or x.shape!=(14,49152) or not all(np.isfinite(z).all() for z in (x,y)):
        raise ValueError("expected 14 complete finite Granite vocabulary rows")
    def logp(v):
        v=v-v.max(axis=1,keepdims=True)
        return v-np.log(np.exp(v).sum(axis=1,keepdims=True))
    a,b=logp(x),logp(y)
    kl=(np.exp(a)*(a-b)).sum(axis=1)
    z,w=(v-v.mean(axis=1,keepdims=True) for v in (x,y))
    denom=np.linalg.norm(z,axis=1)*np.linalg.norm(w,axis=1)
    if np.any(denom==0):raise ValueError("constant vocabulary logits")
    cosine=(z*w).sum(axis=1)/denom
    top=np.partition(x,-2,axis=1)[:,-2:]
    match=x.argmax(1)==y.argmax(1)
    misses=np.flatnonzero((top[:,1]-top[:,0]>=1)&~match).tolist()
    return dict(cosine=cosine.tolist(),kl=kl.tolist(),top1_matches=int(match.sum()),stable_misses=misses,
                pass_all=bool(cosine.min()>=.98 and kl.max()<=.05 and match.sum()>=12 and not misses))
