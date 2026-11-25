"""Frozen Mistral pilot window selection and FP64 loss audit, no torch dependency."""
import numpy as np

DATA_SHA = '204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c'
RECEIPT_SHA = '3d0a3ec185d3794c723a30aa74b24adea90569635cc42e571431a5b68699b752'


def select_windows(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) < 8*129:
        raise ValueError('need eight disjoint 129-token windows')
    starts = [i*(len(ids)-129)//7 for i in range(8)]
    return starts, np.stack([ids[i:i+129] for i in starts]).astype('<i8')


def token_losses(logits, labels):
    logits, labels = np.asarray(logits), np.asarray(labels)
    if (logits.ndim!=3 or logits.dtype!=np.float32 or labels.shape!=logits.shape[:2]
            or labels.dtype.kind not in 'iu' or labels.size==0 or labels.min()<0
            or labels.max()>=logits.shape[2]):
        raise ValueError('invalid logits or target IDs')
    loss = np.empty(labels.shape,dtype='f8')
    for i,row in enumerate(logits):
        values = row.astype('f8')
        if not np.isfinite(values).all(): raise ValueError('nonfinite logits')
        values -= values.max(axis=-1, keepdims=True)
        gold = np.take_along_axis(values,labels[i,:,None],axis=-1)[:,0]
        loss[i] = np.log(np.exp(values).sum(axis=-1))-gold
    return loss


def compare_stream_rows(full, native):
    """Frozen spot check: positions 0..3 of the first and last held-out window."""
    if full.shape!=(8,128,32000) or native.shape!=(2,4,32000) or native.dtype!=np.float32 or full.dtype!=np.float32:
        raise ValueError('wrong full or native logits')
    gold=full[[0,7],:4]
    if (not np.isfinite(native).all() or not np.isfinite(gold).all()
            or not np.array_equal(native.argmax(-1), gold.argmax(-1))
            or not np.allclose(native,gold,atol=.002,rtol=.002)):
        raise ValueError('streamed sample does not match the dense held-out positions')
    return float(np.abs(native-gold).max())
