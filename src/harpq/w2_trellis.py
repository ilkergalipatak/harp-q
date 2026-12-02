"""Experimental two-state W2 coding. Group boundaries need no carried state."""
import numpy as np
from .v4_prefix import open_table

H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]],'f8')*.5
BOOK='5f26666780e9b9a074a3272fc7e12d7354949b74002821d222f2c4f48b81d357'
ROLES=('v4-v4','tc-v4','v4-tc','tc-tc')


def uses_trellis(arm,name):
    if arm not in ROLES:raise ValueError('unknown projection crossover')
    up,down=arm.split('-')
    return (name.endswith('.mlp.up_proj') and up=='tc') or (name.endswith('.mlp.down_proj') and down=='tc')


def descriptor(raw):
    open_table(raw)
    return b'HQTCBK01'+raw[8:]


def open_descriptor(raw):
    if raw[:8]!=b'HQTCBK01':raise ValueError('not a two-state book')
    return open_table(b'HQV4CB01'+raw[8:])


def funded_screen(roles):
    return all(r['wins']>=24 and r['ratios'][0]<=.98 and max(r['ratios'][1:])<=1.02 for r in (roles['up'],roles['down']))


def books(table):
    table=np.asarray(table)
    if table.shape!=(256,4) or table.dtype!=np.dtype('<f2') or not np.isfinite(table).all():raise ValueError('bad V4 book')
    return np.stack([table,(table.astype('f8')@H).astype('<f2')]).astype('f4')


def path(value,labels):
    """Best additive score by (group, step, source state, destination state)."""
    v=np.asarray(value);idx=np.asarray(labels)
    if (v.ndim!=4 or v.shape[-2:]!=(2,2) or min(v.shape[:2])<1 or idx.shape!=v.shape or idx.dtype!='u1'
            or not np.isfinite(v).all() or np.any(idx%2!=np.arange(2))):raise ValueError('bad transition table')
    row=np.arange(len(v));best=np.full((len(v),2),-np.inf);best[:,0]=0;parents=[]
    for step in range(v.shape[1]):
        proposal=best[:,:,None]+v[:,step];p=proposal.argmax(1);parents.append(p)
        best=np.take_along_axis(proposal,p[:,None,:],axis=1)[:,0]
    s=best.argmax(1);out=np.empty(v.shape[:2],'u1')
    for step in reversed(range(v.shape[1])):
        p=parents[step][row,s];out[:,step]=idx[row,step,p,s];s=p
    return out


def decode(raw,r,c,cb):
    if min(r,c)<1 or c%64 or cb.shape!=(2,256,4) or len(raw)!=r*c*18//64:raise ValueError('invalid parent geometry')
    n=r*c//64;s=np.frombuffer(raw,'<f2',count=n).astype('f4')
    if not np.isfinite(s).all() or np.any(s<0):raise ValueError('invalid scale')
    ix=np.frombuffer(raw,'u1',offset=2*n).reshape(n,16);st=np.zeros_like(ix);st[:,1:]=ix[:,:-1]%2
    return (cb[st,ix].reshape(n,64)*s[:,None]).reshape(r,c)
