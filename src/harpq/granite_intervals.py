"""Development-only dense numerical controls, not the HQRA residual wire format."""
import numpy as np
from .anchor_packets import HDR


def interval(w,depth,group=128):
    if depth not in (2,3,4) or group not in (32,128):raise ValueError("invalid interval geometry")
    shape=w.shape;g=np.asarray(w,dtype="f4").reshape(-1,group)
    scale=(abs(g).max(1,keepdims=True)/7).astype("f2").astype("f4")
    mag=(abs(g)/np.where(scale>0,scale,1)).clip(0,7)
    q=np.rint(mag)
    if depth==2:return np.copysign(q*scale,g).reshape(shape)
    lo=np.maximum(q-.5,0);hi=np.minimum(q+.5,7)
    levels=4**(depth-2)
    width=(hi-lo)/levels
    k=np.floor((mag-lo)/width).clip(0,levels-1)
    return np.copysign((lo+(k+.5)*width)*scale,g).reshape(shape)


def rtn(w,bits,group=128):
    if bits not in (6,8) or group not in (32,128):raise ValueError("invalid RTN geometry")
    shape=w.shape;g=np.asarray(w,dtype="f4").reshape(-1,group);cap=(1<<(bits-1))-1
    s=(abs(g).max(1,keepdims=True)/cap).astype("f2").astype("f4")
    return (np.rint(g/np.where(s>0,s,1)).clip(-cap,cap)*s).reshape(shape)


def traffic(depth,group):
    """Design price, not measured IO: same 4096-aligned headers, more base scales."""
    if depth not in range(1,5) or group not in (32,128):raise ValueError("invalid packet geometry")
    physical=compact=0
    for cols in (1024,512):
        for stage in range(depth):
            body=128*cols//4+(2*128*cols//group if stage==0 else 0)
            count=24*8*8
            physical+=count*((HDR.size+body+4095)//4096)*4096;compact+=count*body
    return physical,compact
