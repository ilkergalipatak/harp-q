"""Demand-filled HQRA placement for a single immutable model and precision table."""
from fractions import Fraction

from .anchor_packets import frame_size, length


def sizes(meta, depth):
    rows,cols=meta['shape']
    if (type(depth) is not int or depth not in range(1,5) or rows<=0 or rows%128
            or meta['size']!=[rows//128*frame_size(cols,i) for i in range(4)]):
        raise ValueError('invalid geometry, framed sizes or prefix')
    return sum(meta['size'][:depth]),rows//128*sum(length(cols,i) for i in range(depth))


def choose_slots(index, plan, gpu_bytes, ram_bytes):
    """Greedy saved direct bytes per compact byte, GPU first; no claim of optimality."""
    if set(plan)!=set(index) or any(type(v) is not int or v<0 for v in (gpu_bytes,ram_bytes)):
        raise ValueError('invalid table or capacity')
    costs={n:sizes(index[n],d) for n,d in plan.items()}
    order=sorted(costs,key=lambda n:(-Fraction(*costs[n]),n))
    slots={}
    for tier,limit in [('gpu',gpu_bytes),('ram',ram_bytes)]:
        offset=0
        for name in order:
            size=costs[name][1]
            if name not in slots and size<=limit-offset:
                slots[name]=(tier,offset,size)
                offset+=size
    return slots


def expected_step(index, plan, slots, warm):
    read=h2d=0
    for n,d in plan.items():
        f,b=sizes(index[n],d)
        tier=slots[n][0] if warm and n in slots else 'disk'
        if tier=='disk':read+=f
        if tier!='gpu':h2d+=b
    return [read,h2d]
