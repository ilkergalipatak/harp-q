"""Offline-only four-coordinate error feedback; ordinary V4 decoder and prices."""
import numpy as np


def encode_reference(weight,scales,book,metric,feedback):
    """Slow independent Schur-complement oracle: eliminate the free tail directly."""
    w,s,c,h=(np.asarray(x,'f8') for x in (weight,scales,book,metric))
    if (w.ndim!=2 or not w.size or w.shape[1]%4 or s.shape!=(len(w),w.shape[1]//4) or
            c.ndim!=2 or c.shape[1]!=4 or not 1<=len(c)<=256 or (s<0).any() or
            h.shape!=(w.shape[1],w.shape[1]) or not np.allclose(h,h.T) or
            not all(np.isfinite(v).all() for v in (w,s,c,h))):raise ValueError('invalid feedback inputs')
    try:np.linalg.cholesky(h)
    except np.linalg.LinAlgError as ex:raise ValueError('metric is not positive definite') from ex
    work=w.copy();codes=[]
    for j in range(0,w.shape[1],4):
        block=slice(j,j+4);tail=slice(j+4,None);cross=h[block,tail]
        gain=np.linalg.solve(h[tail,tail],cross.T).T if cross.size else cross
        m=h[block,block]-gain@cross.T
        words=s[:,j//4,None,None]*c;diff=work[:,None,block]-words
        ids=((diff@m)*diff).sum(-1).argmin(1);codes.append(ids.astype('u1'))
        if feedback:work[:,tail]+=diff[np.arange(len(w)),ids]@gain
    return np.stack(codes,axis=1)


def screen(energy):
    a=np.asarray(energy,'f8')
    if a.shape!=(32,32,2,3) or not np.isfinite(a).all() or a.min()<0:raise ValueError('wrong energy panel')
    stats={}
    for label,sl in [('train',slice(0,16)),('left',slice(16,24)),('right',slice(24,32)),('held',slice(16,32))]:
        v=a[:,sl].sum(1)
        if np.any(v[:,:,0]<=0):raise ValueError('unobserved endpoint in layer')
        ratios=v/v[:,:,[0]]
        stats[label]=dict(no_feedback=ratios[:,:,1].mean(0).tolist(),
                          feedback=ratios[:,:,2].mean(0).tolist(),w2_layers=int((ratios[:,0,2]<1).sum()))
    held=stats['held'];passed=(all(z['feedback'][0]<=.95 and z['feedback'][1]<=1.02 for z in (stats['left'],stats['right'],held))
                              and held['w2_layers']>=24 and held['feedback'][0]<held['no_feedback'][0])
    return dict(split=stats,advance=bool(passed))


def crossfit(first,last,dense):
    a,b,c=map(np.asarray,(first,last,dense))
    if (any(v.shape!=(32,32,2,3) for v in (a,b,c)) or not np.array_equal(a[:,:,:,0],b[:,:,:,0])
            or not np.array_equal(a[:,:,:,0],c[:,:,:,0])):raise ValueError('cross-fit stock differs')
    forward,reverse,full=screen(a),screen(np.roll(b,16,axis=1)),screen(c)
    return dict(forward=forward,reverse=reverse,matched_full=full,
                advance=bool(forward['advance'] and reverse['advance'] and
                             forward['split']['held']['feedback'][0]<full['split']['held']['feedback'][0]))


def remaining_stripes():
    used={0,7,16,23,32,39,48,55,64,71,80,87,96,103,110,111}
    return tuple(k for k in range(112) if k not in used)


def confirm_assignment(first,last):
    a,b=map(np.asarray,(first,last))
    if (a.shape!=(32,32,2,2) or b.shape!=a.shape or not np.array_equal(a[:,:,:,0],b[:,:,:,0])
            or not all(np.isfinite(v).all() and v.min()>=0 for v in (a,b))):
        raise ValueError('invalid independent assignment confirmation')
    out={};passed=True
    for name,v in [('forward',a),('reverse',np.roll(b,16,axis=1))]:
        out[name]={}
        for label,sl in [('held',slice(16,32)),('left',slice(16,24)),('right',slice(24,32))]:
            e=v[:,sl].sum(1)
            if np.any(e[:,:,0]<=0):raise ValueError('absent original endpoint')
            ratio=e[:,:,1]/e[:,:,0];w2,w4=ratio.mean(0);count=int((ratio[:,0]<1).sum())
            out[name][label]=dict(w2=float(w2),w4=float(w4),w2_layers=count)
            passed=passed and w2<=.95 and w4<=1.02 and (label!='held' or count>=24)
    return dict(folds=out,advance=bool(passed))
