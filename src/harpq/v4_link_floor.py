"""Optimistic Gen4 x16 service bounds for one dense, all-GPU V4 decode position."""
from .anchor_packets import length as att
from .w2_first import length as gate

BYTES_PER_MS=32_000_000  # 16 GT/s × 16 lanes ÷ 8; even line coding overhead is ignored.


def link_floor(demand,resident):
    if any(type(i)!=int or i<0 for i in (demand,resident)):raise ValueError('nonnegative byte counts required')
    n=max(0,demand-resident)
    return dict(bytes=n,ms=n/BYTES_PER_MS)


def payload(deep):
    if type(deep)!=int or not 0<=deep<=60:raise ValueError('invalid W6 groups')
    z=dict(attention=32*(32+8+8+32)*sum(att(4096,j) for j in range(3)),
           gate=32*112*(gate(4096,'g0')+gate(4096,'t1')),up=32*112*36*4096,down=32*32*36*14336)
    return dict(**z,parents=sum(z.values()),optional=32*(20+60+deep)*34*4096)
