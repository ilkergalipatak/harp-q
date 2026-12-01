"""Internal six-layer FP16 codebook; groups are indivisible in the even/odd split."""
import numpy as np
from .down_fallback import geometry
from .wmt_panel import paired

MODES=('ordinary-dynamic','ordinary-static','local-dynamic','local-static')

def teacher_summary(docs,lens,scores):
    if set(scores)!=set(MODES):raise ValueError('need all four registered controls')
    tests={a+'_vs_'+b:paired(docs,lens,scores[a],scores[b]) for a,b in
           [('local-dynamic','ordinary-dynamic'),('local-dynamic','local-static'),('local-static','ordinary-static')]}
    return dict(nll={a:float(np.sum(scores[a])/sum(lens)) for a in MODES},comparisons=tests,
                advance=all(tests['local-dynamic_vs_'+b]['upper95_nll']<0 for b in ('ordinary-dynamic','local-static')))

def training_groups():
    return np.repeat(np.arange(128)%2==0,4)


def gain_bound(low,high):
    """Supremal relative improvement over highest-energy band for the diagonal proxy."""
    a,b=np.asarray(low,'f8'),np.asarray(high,'f8')
    if (a.ndim!=1 or len(a)<2 or a.shape!=b.shape or not np.isfinite([a,b]).all()
            or np.any(b<=0) or np.any(a<b)):
        raise ValueError('need positive layer errors and nonnegative gains')
    g=a-b
    # Normalize e[i]=1 for the energy winner. For an alternative j with positive
    # improvement, zeroing other energies can only reduce the denominator. The
    # resulting (x*g[j]-g[i])/(b[i]+x*a[j]) is nondecreasing on x=e[j] in [0,1].
    ratios=(g[None,:]-g[:,None])/(b[:,None]+a[None,:])
    i,j=map(int,np.unravel_index(ratios.argmax(),ratios.shape));v=float(ratios[i,j])
    return dict(fraction=v,pair=[i,j] if v else None)

def unwire(b):
    if len(b)!=4096 or any(b[96:]):raise ValueError('wrong local table length or padding')
    x=np.frombuffer(b[:96],'<f2').reshape(6,8);_,lo,hi=geometry(2)
    if not np.isfinite(x).all() or (x<lo).any() or (x>hi).any():raise ValueError('outside W4 cells')
    return x

def wire(x):
    a=np.asarray(x)
    if a.shape!=(6,8) or a.dtype!=np.float16:raise ValueError('need six FP16 W4 tables')
    b=a.astype('<f2',copy=False).tobytes()+bytes(4000);unwire(b);return b
