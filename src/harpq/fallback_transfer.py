"""Frozen paired development comparison; use whole windows, never IID token intervals."""
import numpy as np
from .mistral_gate_scale import decision


def transfer(learned,ordinary,q4):
    rows={}
    for arm,x,y in [('learned_vs_ordinary',learned,ordinary),('learned_vs_q4',learned,q4),
                    ('ordinary_vs_q4',ordinary,q4)]:
        d=decision(x,y)
        rows[arm]={name:float(100*np.expm1(d[k])) for name,k in
                   [('prompt','prompt_nll'),('all','all_nll'),('suffix','suffix_nll'),('upper','suffix_upper95')]}
        rows[arm]['favorable_windows']=int(np.count_nonzero((np.asarray(x)-y)[:,16:].mean(1)<0))
    a=rows['learned_vs_ordinary'];b=rows['learned_vs_q4']
    internal=a['upper']<0 and a['all']<=0;external=b['upper']<=1
    return dict(rows=rows,internal=internal,against_q4=external,advance=internal and external)
