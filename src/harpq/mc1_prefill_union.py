"""Internal co-ready MBL1 wire: per-position maps, one copy of each selected band."""
from hashlib import sha256
import numpy as np


def prefix_coverage(routes, bands):
    """Count distinct (layer, band) bodies across each observed prompt prefix."""
    a=np.asarray(routes)
    if (a.ndim!=3 or a.dtype.kind not in 'iu' or type(bands)!=int or not 1<=bands<=224
            or not 1<=len(a)<=16 or not a.shape[1] or not 0<a.shape[2]<=bands
            or a.min()<0 or a.max()>=bands or np.any(np.diff(np.sort(a,axis=2),axis=2)==0)):
        raise ValueError('invalid prompt ranks')
    seen=np.zeros((a.shape[1],bands),dtype=bool);layers=np.arange(a.shape[1])[:,None];out=[]
    for token in a:
        seen[layers,token]=True;out.append(int(seen.sum()))
    return out


def union_ids(routes, bands):
    if (type(bands) is not int or not 1 <= bands <= 224 or
            not isinstance(routes, (list,tuple)) or not 1 <= len(routes) <= 16):
        raise ValueError('expected one to sixteen ready routes')
    union = set()
    for row in routes:
        if (not isinstance(row, (list,tuple)) or
                any(type(i) is not int or not 0 <= i < bands for i in row) or
                list(row) != sorted(set(row))):
            raise ValueError('invalid sorted band IDs')
        union.update(row)
    return sorted(union)


def group_wire(bodies, routes, rows, cols, *, absent=False):
    if (type(rows) is not int or type(cols) is not int or not 256<=rows<=4096 or rows%256
            or not 128<=cols<=14336 or cols%128 or not isinstance(bodies,dict) or type(absent) is not bool):
        raise ValueError('invalid MBL1 group geometry or bodies')
    ids = union_ids(routes, cols//64)
    if set(bodies) != (set() if absent else set(ids)) or any(
            type(i) is not int or not isinstance(v,bytes) or len(v)!=rows*16 for i,v in bodies.items()):
        raise ValueError('body set does not match the complete requested union')
    if not bodies:
        return b''
    slots = {i:j for j,i in enumerate(ids)}
    tables = np.full((len(routes),1024), -1, dtype='<i4')
    for table, row in zip(tables, routes, strict=True):
        for i in row:
            table[i] = slots[i]
    return b''.join([tables.tobytes(), *(bodies[i] for i in ids)])


def row_fingerprints(wire, positions, rows, cols):
    """Audit actual wire bytes as ordinary width-one leaves, without the input routes."""
    if (not isinstance(wire,bytes) or type(positions) is not int or not 1<=positions<=16 or
            type(rows) is not int or not 256<=rows<=4096 or rows%256 or
            type(cols) is not int or not 128<=cols<=14336 or cols%128):
        raise ValueError('invalid grouped wire shape')
    if not wire:
        return [sha256(b'').hexdigest()]*positions
    start = 4096*positions
    band = rows*16
    count, remainder = divmod(len(wire)-start, band)
    if not 1<=count<=cols//64 or remainder:
        raise ValueError('invalid shared body length')
    tables = np.frombuffer(wire, '<i4', count=positions*1024).reshape(positions,1024)
    used = tables>=0
    all_ids = np.flatnonzero(used.any(0))
    if (len(all_ids)!=count or (tables < -1).any() or all_ids[-1]>=cols//64 or
            np.any(used[:,all_ids] & (tables[:,all_ids]!=np.arange(count)))):
        raise ValueError('invalid shared slot map')
    records = []
    body = memoryview(wire)[start:]
    for table, live in zip(tables, used, strict=True):
        digest = sha256()
        if live.any():
            compact = np.full(1024,-1,dtype='<i4')
            compact[live] = np.arange(live.sum())
            digest.update(compact.tobytes())
            for slot in table[live].tolist():
                digest.update(body[slot*band:(slot+1)*band])
        records.append(digest.hexdigest())
    return records
