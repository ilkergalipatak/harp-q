"""Three chained real Mixtral blocks. Packet names are local to each block's package."""
from collections import Counter
import numpy as np
from .mixtral_plan import FIRST, block_shards, block_tensors

SECOND='model-00002-of-00019.safetensors'
SECOND_SIZE=4983004016
SECOND_SHA='ae019aa5319535c0f14629cc009da551e86ec385315bf4bb871f23547ad4fa59'
THIRD='model-00003-of-00019.safetensors'
THIRD_SIZE=4983004016
THIRD_SHA='09621567158d20692972a3458463550ea5a1ab2e327f4937aa27512e201fbdf1'
OLD_PINS='51b0f7612bfc584a988d67ac18c0dc224429cfd5c2640a92b39790f26ebd873c'
STARTS=(1000,40000,80000,120000,160000,200000,240000,280000,320000)
NEW_IDS_SHA='ce5432904204c4369e31919b7dc99e14e55ee32dbf8a8d0a70d43427a1e8e3ef'


def new_panel(path):
    from io import BytesIO
    from .lazy_experts import bound_bytes
    ids=np.load(BytesIO(bound_bytes(path,NEW_IDS_SHA,65536)),allow_pickle=False)
    if ids.shape!=(9,62) or ids.dtype!=np.int64:raise ValueError('unexpected frozen panel')
    return ids


def compulsory_reads(plan,seen,measured):
    counts=[0,0,0]  # logical requests, hits, aligned bytes read
    for entry in plan:
        if entry[0]=='harpq_extent':
            counts[0]+=1
            if entry in seen:
                counts[1]+=1
                continue
            seen.add(entry);counts[2]+=entry[-1]
        yield entry
    if measured!=counts:raise ValueError(f'native counters vs independent first-use plan: {measured} != {counts}')


def fresh_tokens(corpus,starts,old):
    if (corpus.shape!=(334660,) or corpus.dtype!=np.int64 or corpus.min()<0 or corpus.max()>=32000
            or len(starts)!=64 or old.shape!=(64,65) or old.dtype!=np.int64 or
            not all(np.array_equal(corpus[s:s+65],row) for s,row in zip(starts,old,strict=True))):
        raise ValueError('corpus or tokenizer does not reproduce frozen source')
    seen={tuple(row[j:j+12]) for row in old for j in range(54)}
    for s in STARTS:
        grams={tuple(corpus[j:j+12]) for j in range(s,s+51)}
        if any(s<t+65+64 and t<s+62+64 for t in starts) or grams & seen:
            raise ValueError('overlapping old or duplicated new text')
        seen.update(grams)
    return np.stack([corpus[s:s+62] for s in STARTS])


def layer_keys(index,layer):
    if type(layer) is not int or layer not in range(5):raise ValueError('only complete blocks 0..4')
    block_shards(index,layer)
    keys=block_tensors(layer)
    expected=({FIRST:31},{FIRST:19,SECOND:12},{SECOND:31},{SECOND:12,THIRD:19},{THIRD:31})[layer]
    if Counter(index[k] for k in keys)!=expected:raise ValueError('wrong layer shard allocation')
    return {k.replace(f'model.layers.{layer}.','model.layers.0.',1):k for k in keys}


def depth_summary(mixed,high):
    return _summary(mixed,high,3,0)


def extended_summary(mixed,high):
    return _summary(mixed,high,5,2)


def _summary(mixed,high,count,baseline):
    x,y=(np.asarray(a,dtype='f8') for a in (mixed,high))
    if any(a.shape!=(count,8,56) or not np.isfinite(a).all() or a.min()<0 for a in (x,y)):
        raise ValueError('expected complete layers of eight paired 56-token requests')
    d=(x-y).mean(axis=2)
    draws=np.random.default_rng(20261129).integers(8,size=(10000,8))
    def metric(v):
        return dict(mean=float(v.mean()),per_context=v.tolist(),
                    interval=np.quantile(v[draws].mean(axis=1),[.025,.975]).tolist())
    net=metric(d[-1]-d[baseline])
    lo,hi=net['interval']
    return dict(mixed=x.mean(axis=(1,2)).tolist(),high=y.mean(axis=(1,2)).tolist(),
                delta=[metric(v) for v in d],adjacent=[metric(v) for v in np.diff(d,axis=0)],
                net=net,direction='increase' if lo>0 else 'decrease' if hi<0 else 'uncertain',
                delta_by_time_bin=(x-y).reshape(count,8,7,8).mean(axis=(1,3)).tolist())
