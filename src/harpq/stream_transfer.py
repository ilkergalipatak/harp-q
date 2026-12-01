"""Two predeclared development shape checks; no test of population quality."""
import numpy as np
from .fallback_history import fidelity

ARMS=('dev-ordinary','dev-learned')
ROWS=(0,32)

def inputs(panel,row):
    a=np.asarray(panel)
    if (a.shape!=(64,65) or a.dtype!=np.int64 or a.min()<0 or a.max()>=32000 or
        type(row)!=int or row not in ROWS):raise ValueError('unregistered development window')
    return a[row,:64]

def contrast(physical,reference):
    x,y=[np.asarray(a,'f8') for a in (physical,reference)]
    if x.shape!=(2,2,64) or y.shape!=x.shape:raise ValueError('need two rows x two arms x 64')
    cases=[[fidelity(x[i,k],y[i,k]) for k in range(2)] for i in range(2)]
    def effects(a):return (a[:,1,16:]-a[:,0,16:]).mean(1)
    e,f=effects(x),effects(y);gap=float(e.mean()-f.mean())
    return dict(cases=cases,effect_gap_nats=gap,physical_row_pct=(100*np.expm1(e)).tolist(),
                physical_pct=float(100*np.expm1(e.mean())),dense_pct=float(100*np.expm1(f.mean())),
                passed=bool(all(v['passed'] for row in cases for v in row) and abs(gap)<=.003))
