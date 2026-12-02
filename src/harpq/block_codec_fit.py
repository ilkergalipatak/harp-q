"""An eight-bit, offline-selected codec map. It cannot change token purchase quotas."""
import numpy as np

INPUT='3cc4bb6201e2f12c87e490ed4b51bf6e4bca0eb340c9b0423c6207e485894778'
ARMS=('base',*(f'{r}{i}' for r in ('up','down') for i in range(4)))


def use_bit(bits,name):
    if type(bits)!=int or not 0<=bits<256:raise ValueError('invalid codec mask')
    role=name.split('.')[-1];i=int(name.split('.')[2])
    if not 0<=i<32:raise ValueError('unknown layer')
    if role not in ('up_proj','down_proj'):return False
    return bool(bits & (1<<(i//8+4*int(role=='down_proj'))))


def fit_bits(loss):
    x=np.asarray(loss,'f8')
    if x.shape!=(9,32) or not np.isfinite(x).all() or np.any(x<0):raise ValueError('invalid fit panel')
    bits=0;rows={}
    for j,k in enumerate(ARMS[1:]):
        v=x[j+1]-x[0];m=float(v.mean());se=float(v.std(ddof=1)/np.sqrt(32));halves=v.reshape(2,16).mean(1)
        keep=bool(max(halves)<0 and m+se<0)
        if keep:bits|=1<<j
        rows[k]=dict(mean=m,se=se,halves=halves.tolist(),selected=keep)
    return bits,rows
