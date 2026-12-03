import numpy as np


def check_reads(mask, trace):
    if (mask.ndim!=2 or mask.dtype!=np.bool_ or not mask.size or
            not (2*mask.sum(1)==mask.shape[1]).all()):
        raise ValueError("expected one half of each layer")
    expected=[]
    for i,choices in enumerate(mask):
        start=i*len(choices)
        for j in range(len(choices)):
            expected.append((start+j,0))
            if not i%2: expected.append((start+j,1))
        expected.extend((start+j, 1 if i%2 else 2) for j in np.flatnonzero(choices))
    if [tuple(t) for t in trace]!=expected:
        raise ValueError("mismatched demand order, dependency or purchase")
    return [sum(s==n for _,s in expected) for n in range(3)]
