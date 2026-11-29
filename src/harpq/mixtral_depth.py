"""Three chained real Mixtral blocks. Packet names are local to each block's package."""
from collections import Counter
import numpy as np
from .mixtral_plan import FIRST, block_shards, block_tensors

SECOND='model-00002-of-00019.safetensors'
SECOND_SIZE=4983004016
SECOND_SHA='ae019aa5319535c0f14629cc009da551e86ec385315bf4bb871f23547ad4fa59'


def layer_keys(index,layer):
    if type(layer) is not int or layer not in (0,1,2):raise ValueError('depth pilot is blocks 0..2 only')
    block_shards(index,layer)
    keys=block_tensors(layer)
    expected=({FIRST:31},{FIRST:19,SECOND:12},{SECOND:31})[layer]
    if Counter(index[k] for k in keys)!=expected:raise ValueError('wrong layer shard allocation')
    return {k.replace(f'model.layers.{layer}.','model.layers.0.',1):k for k in keys}


def depth_summary(mixed,high):
    x,y=(np.asarray(a,dtype='f8') for a in (mixed,high))
    if any(a.shape!=(3,8,56) or not np.isfinite(a).all() or a.min()<0 for a in (x,y)):
        raise ValueError('expected three layers of eight paired 56-token requests')
    d=(x-y).mean(axis=2)
    draws=np.random.default_rng(20261129).integers(8,size=(10000,8))
    def metric(v):
        return dict(mean=float(v.mean()),per_context=v.tolist(),
                    interval=np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist())
    net=metric(d[2]-d[0])
    lo,hi=net['interval']
    return dict(mixed=x.mean(axis=(1,2)).tolist(),high=y.mean(axis=(1,2)).tolist(),
                delta=[metric(v) for v in d],adjacent=[metric(v) for v in np.diff(d,axis=0)],
                net=net,direction='increase' if lo>0 else 'decrease' if hi<0 else 'uncertain',
                delta_by_time_bin=(x-y).reshape(3,8,7,8).mean(axis=(1,3)).tolist())
