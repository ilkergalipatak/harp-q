"""Mutually exclusive comparisons of three observed choices at a common input."""
import numpy as np


def counts(physical,issued,final):
    rows=[np.asarray(v) for v in (physical,issued,final)]
    if any(v.shape!=rows[0].shape or v.ndim!=3 or v.size==0 or v.dtype.kind not in 'iu' for v in rows):
        raise ValueError('need three aligned, nonempty position/layer/page arrays')
    def partition(p,i,f):
        pi,pf,fi=(np.all(x==y,axis=-1) for x,y in ((p,i),(p,f),(f,i)))
        return dict(all_equal=int((pi&pf).sum()),only_final_differs=int((pi&~pf).sum()),
                    only_physical_differs=int((fi&~pi).sum()),only_issued_differs=int((pf&~pi).sum()),
                    all_differ=int((~pi&~pf&~fi).sum()))
    return dict(order=partition(*rows),set=partition(*(np.sort(v,axis=-1) for v in rows)))
