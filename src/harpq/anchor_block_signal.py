"""Blockwise counterfactuals on the fixed 32-layer Mistral W6 baseline."""
import numpy as np


def single(layer=None, depth=3):
    if layer is None and depth==3:
        return (3,)*32
    if type(layer) is not int or not 0<=layer<32 or depth not in (2,4):
        raise ValueError('expected an isolated W4 or W8 Mistral block')
    return tuple(depth if k==layer else 3 for k in range(32))


def pair_plan(donor, receiver):
    down,up=single(donor,2),single(receiver,4)
    if donor==receiver:
        raise ValueError('one stage cannot be donated to the same block')
    return tuple(a+b-3 for a,b in zip(down,up))


def depth_groups(plans, layer):
    if not plans or not 0<=layer<32 or any(len(p)!=32 or p[layer] not in (2,3,4) for p in plans):
        raise ValueError('incomplete depth plans')
    return {d:[i for i,p in enumerate(plans) if p[layer]==d]
            for d in sorted({p[layer] for p in plans})}


def best_pair(base, down, up):
    base,down,up=(np.asarray(v,dtype='f8') for v in (base,down,up))
    if (base.shape!=(32,) or down.shape!=(32,32) or up.shape!=down.shape or
            not all(np.isfinite(v).all() for v in (base,down,up))):
        raise ValueError('expected 65 matched panels of 32 window losses')
    d,u=(v-base for v in (down,up))
    value,i,j=min((float(d[i].mean()+u[j].mean()),i,j)
                  for i in range(32) for j in range(32) if i!=j)
    return i,j,value


def apply_grouped(x, plans, layer, project, concatenate):
    """A world is a complete contiguous minibatch. Never concatenate along the token axis."""
    groups=depth_groups(plans,layer)
    if x.ndim!=3 or not len(x) or len(x)%len(plans):
        raise ValueError('incomplete or flattened world minibatch')
    if len(groups)==1:
        return project(x,next(iter(groups)))
    chunk=len(x)//len(plans)
    per_world=x.reshape(len(plans),chunk,*x.shape[1:])
    outputs=[None]*len(plans)
    for d,which in groups.items():
        y=project(per_world[which].reshape(-1,*x.shape[1:]),d)
        for i,k in enumerate(which):outputs[k]=y[i*chunk:(i+1)*chunk]
    return concatenate(outputs)
