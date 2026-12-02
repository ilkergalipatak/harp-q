"""Opt-in W2 reconstruction and row-stripe W4 refinements. Original HQRA is unchanged."""
import numpy as np
from hashlib import sha256
from .anchor_packets import frame,frame_size,length,unframe

ARMS={'base':('stock','none'),'fit':('fit','none'),'energy':('stock','energy'),
      'static-fit':('fit','static'),'energy-fit':('fit','energy'),'full':('stock','all')}
NAMES=tuple(f'model.layers.{i}.mlp.{p}_proj' for i in range(32) for p in ('gate','up','down'))
_digits=(np.arange(256,dtype='u1')[:,None]>>np.array([0,2,4,6],'u1'))&3
_high=_digits&1
_count=_high.sum(1,dtype='u1')
_sum=_digits.sum(1,dtype='u1')
_high_low=(_high[:,None,:]*_digits[None,:,:]).sum(2,dtype='u1')


def parts(base,cols):
    if len(base)!=length(cols,0):raise ValueError('wrong W2 stripe')
    s=np.frombuffer(base,'<f2',count=cols).astype('f4')
    if not np.isfinite(s).all() or s.min()<0:raise ValueError('invalid W2 scale')
    return s,np.frombuffer(base,'u1',offset=2*cols).reshape(cols,32)


def terms(base,low,cols):
    if len(low)!=length(cols,1):raise ValueError('incomplete W4 teacher')
    s,b=parts(base,cols);l=np.frombuffer(low,'u1').reshape(b.shape)
    counts=_count[b].sum(1,dtype='i4');hi=_high_low[b,l].sum(1,dtype='i4')
    sums=_sum[l].sum(1,dtype='i4')
    s2=s.astype('f8')**2
    return np.array([[np.sum(s2*(sums-hi)),np.sum(s2*(128-counts))],
                     [np.sum(s2*(4*counts+hi)),np.sum(s2*counts)]])


def centroids(v):
    a=np.asarray(v,'f8')
    if a.shape!=(2,2) or not np.isfinite(a).all() or a.min()<0:raise ValueError('invalid moments')
    c=np.divide(a[:,0],a[:,1],where=a[:,1]>0,out=np.array([1.,5.])).astype('f4')
    if not (0<=c[0]<=3 and 4<=c[1]<=7):raise ValueError('centroid escaped its original cell')
    return c.tolist()


def base_decode(base,cols,c):
    s,b=parts(base,cols);hi=_digits[b].reshape(cols,128)
    values=np.asarray(c,'f4')
    if values.shape!=(2,) or not (0<=values[0]<=3 and 4<=values[1]<=7):raise ValueError('bad W2 magnitudes')
    mag=values[hi&1];return (np.where(hi>=2,-mag,mag)*s[:,None]).reshape(128,cols)


def select_rows(v,rule,layer):
    x=np.asarray(v)
    if x.ndim!=1 or x.size%512 or not x.size or not np.isfinite(x).all():raise ValueError('bad base vector')
    n=x.size//128
    if rule=='energy':
        energy=np.square(x.reshape(n,128).astype('f8')).sum(1)
        return np.sort(np.argsort(-energy,kind='stable')[:n//4]).tolist()
    if rule=='static':return list(range(layer%4,n,4))
    if rule=='none':return []
    if rule=='all':return list(range(n))
    raise ValueError('unregistered rule')


def framed_bill(stripe,cols,ids,rows):
    if stripe!=128 or rows<=0 or rows%128 or len(set(ids))!=len(ids) or any(
            type(i)!=int or not 0<=i<rows//128 for i in ids):raise ValueError('invalid paid stripes')
    return len(ids)*frame_size(cols,1)


def open_selected(blob,name,row,cols,parent,seal,crc):
    if sha256(parent).hexdigest()!=seal[0]:raise ValueError('unbound W2 payload')
    ancestor=sha256(frame(name,row,cols,0,bytes(32),parent,crc)).digest()
    body=unframe(blob,name,row,cols,1,ancestor,crc)
    if sha256(body).hexdigest()!=seal[1]:raise ValueError('unbound W4 payload')
    return body


def recover(raw,ids,*,rows=64):
    """Restore all 64 losses outside the scorer; it never receives the 65th ID."""
    if rows not in (16,32,64) or ids.shape!=(rows,65) or ids.dtype!=np.int64 or ids.min()<0 or ids.max()>=32000:raise ValueError('bad targets')
    for k,shape,dtype in [('known',(rows,63),'f4'),('last',(rows,32000),'f4'),('lz',(rows,64),'f8'),('top',(rows,64),'u2')]:
        if raw[k].shape!=shape or raw[k].dtype!=dtype or not np.isfinite(raw[k]).all():raise ValueError('invalid compact logits')
    if raw['top'].max()>=32000:raise ValueError('invalid top ID')
    chosen=np.column_stack((raw['known'],raw['last'][np.arange(rows),ids[:,-1]]))
    loss=raw['lz']-chosen
    if loss.min()<0:raise ValueError('negative NLL')
    return loss


def contrast(a,b):
    x,y=(np.asarray(z,'f8') for z in (a,b))
    if any(z.shape!=(64,64) or not np.isfinite(z).all() or z.min()<0 for z in (x,y)):raise ValueError('bad loss panel')
    delta=(x-y)[:,16:].mean(1)
    draws=np.random.default_rng(620476).integers(0,64,(10000,64))
    mean=float(delta.mean());upper=float(np.quantile(delta[draws].mean(1),.95))
    return dict(mean_nll=mean,upper95_nll=upper,relative_ppl_pct=100*float(np.expm1(mean)),
                upper95_pct=100*float(np.expm1(upper)),half_ppl_pct=[100*float(np.expm1(d.mean())) for d in np.split(delta,2)],
                wins=int((delta<0).sum()))


def block_table(error):
    w=np.asarray(error)
    if w.ndim!=2 or min(w.shape)<=0 or any(z%128 for z in w.shape) or not np.isfinite(w).all():raise ValueError('invalid residual matrix')
    r,c=w.shape;e=(w.astype('f8')**2).reshape(r//128,128,c//128,128).sum((1,3))
    return (e/max(e.max(),1e-30)).astype('f2')


def diagnostic_rows(x,table,error,rule):
    x=np.asarray(x);t=np.asarray(table)
    if (x.ndim!=1 or t.ndim!=2 or x.size!=128*t.shape[1] or t.shape[0]%4 or t.dtype!='f2'
            or not np.isfinite(t).all() or not np.isfinite(x).all()):raise ValueError('bad predictor')
    k=t.shape[0]//4
    if rule=='predict':score=t.astype('f8')@(x.astype('f8').reshape(-1,128)**2).sum(1)
    elif rule in ('oracle25','oracle75'):
        e=np.asarray(error)
        if e.shape!=(128*t.shape[0],) or not np.isfinite(e).all():raise ValueError('missing actual residual')
        score=(e.astype('f8').reshape(-1,128)**2).sum(1)
        if rule=='oracle75':k*=3
    else:raise ValueError('unknown ranking')
    return np.sort(np.argsort(-score,kind='stable')[:k]).tolist()
