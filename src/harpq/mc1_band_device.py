"""Internal MBL1 GPU payload: a bounded slot map followed only by selected bodies."""
import numpy as np


def leaf_wire(bodies, rows, cols):
    if (type(rows) is not int or type(cols) is not int or not 256<=rows<=4096 or rows%256 or
            not 128<=cols<=14336 or cols%128 or not isinstance(bodies,dict)):
        raise ValueError('invalid MC1 leaf geometry')
    if any(type(k) is not int or not 0<=k<cols//64 or not isinstance(v,bytes) or
           len(v)!=rows*16 for k,v in bodies.items()):
        raise ValueError('unexpected band ID or payload length')
    if not bodies:return b''
    ordered=sorted(bodies)
    slots=np.full(1024,-1,dtype='<i4')
    slots[ordered]=np.arange(len(ordered),dtype='<i4')
    return b''.join([slots.tobytes(),*(bodies[i] for i in ordered)])
