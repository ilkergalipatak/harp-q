"""Fixed one-layer and contiguous-block interventions. No mask is fitted here."""
import numpy as np

MASKS={'base':frozenset(),**{f's{i:02d}':frozenset([i]) for i in range(32)},
       **{f'b{i}':frozenset(range(8*i,8*i+8)) for i in range(4)}}


def modes():return tuple(MASKS)


def use_alt(mode,name,side):
    if side not in ('add','remove') or mode not in MASKS:raise ValueError('invalid intervention')
    if not name.endswith('.mlp.down_proj'):return False
    layer=int(name.split('.')[2])
    if layer not in range(32):raise ValueError('missing layer')
    return (layer in MASKS[mode])!=(side=='remove')


def summary(delta,full,geometry):
    x=np.asarray(delta,'f8');f=np.asarray(full,'f8');g=np.asarray(geometry,'f8')
    if (x.shape!=(2,36,64) or f.shape!=(64,) or g.shape!=(32,) or
            not all(np.isfinite(v).all() for v in (x,f,g))):raise ValueError('invalid paired shapes')
    mean=x.mean(-1)
    counts=np.random.default_rng(620519).multinomial(64,np.full(64,1/64),size=10000)
    radius=float(np.quantile(np.max(np.abs((counts@x.reshape(72,64).T)/64-mean.ravel()),axis=1),.95))
    out=dict(full=float(f.mean()),same_sign_layers=int(np.sum(mean[0,:32]*mean[1,:32]>0)),simultaneous_radius=radius)
    for j,side in enumerate(('add','remove')):
        data={};single={};block={}
        for k,mode in enumerate(modes()[1:]):
            m=float(mean[j,k]);row=dict(mean=m,halves=x[j,k].reshape(2,32).mean(1).tolist(),ci=[m-radius,m+radius])
            (single if k<32 else block)[mode]=row
        data.update(single=single,block=block,positive_layers=int(np.sum(mean[j,:32]>0)),
                    opposite_to_local_sse=int(np.sum(mean[j,:32]*g<0)),
                    sum_single_minus_full=float(mean[j,:32].sum()-f.mean()),
                    sum_blocks_minus_full=float(mean[j,32:].sum()-f.mean()))
        out[side]=data
    return out
