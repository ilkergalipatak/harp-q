"""Two protected native Q4 lanes in each group of 32 input channels."""
import numpy as np


def choose(x):
    a=np.asarray(x)
    if (a.ndim!=2 or not a.size or a.shape[1]%32 or a.dtype.kind!="f"
            or not np.isfinite(a).all()):
        raise ValueError("expected finite activation positions by channels")
    energy=np.sum(a.astype(np.float64)**2,axis=0).reshape(-1,32)
    return np.sort(np.argsort(-energy,axis=1,kind="stable")[:,:2],axis=1).astype("u1")


def encode(lanes):
    a=np.asarray(lanes)
    if (not a.size or a.shape[-1:]!=(2,) or a.dtype.kind not in "iu" or a.size%8
            or np.any(a<0) or np.any(a>=32) or np.any(a[...,0]>=a[...,1])):
        raise ValueError("expected sorted, distinct five-bit pairs filling whole bytes")
    bits=(a.astype("u1").reshape(-1,1)>>np.arange(5,dtype="u1"))&1
    return np.packbits(bits,bitorder="little").tobytes()


def decode(raw,shape):
    if len(raw)*8!=int(np.prod(shape))*5:
        raise ValueError("incorrect selector length")
    b=np.unpackbits(np.frombuffer(raw,"u1"),bitorder="little").reshape(-1,5)
    lanes=(b @ (1<<np.arange(5,dtype="u1"))).reshape(shape)
    if encode(lanes)!=raw:
        raise ValueError("noncanonical selector")
    return lanes


def mask(lanes, width):
    a=np.asarray(lanes)
    if (width%32 or a.shape!=(width//32,2) or a.dtype.kind not in "iu"
            or np.any(a<0) or np.any(a>=32) or np.any(a[:,0]>=a[:,1])):
        raise ValueError("invalid protected lanes for matrix width")
    flag=np.zeros((width//32,32),bool)
    np.put_along_axis(flag,a.astype(np.intp),True,axis=1)
    return flag.ravel()


def lane_ranks(lanes, width):
    """Protected bit index or complemented terminal bit index for each channel."""
    if not 0 < width <= 32768:
        raise ValueError("rank must fit signed int16")
    keep = mask(lanes, width)
    return np.where(keep, np.cumsum(keep)-1, -np.cumsum(~keep)).astype(np.int16)


def split(digits,lanes):
    q=np.asarray(digits)
    if q.ndim!=2 or not q.size or q.dtype!=np.uint8 or q.max()>3:
        raise ValueError("expected two-bit unsigned native residual digits")
    flags=mask(lanes,q.shape[1])
    if q[:,flags].size%8:
        raise ValueError("each plane must contain whole bytes")
    packed=lambda z:np.packbits(z,bitorder="little").tobytes()
    return packed(q>>1)+packed(q[:,flags]&1),packed(q[:,~flags]&1)


def restore(middle,terminal,lanes,shape):
    rows,cols=shape
    flags=mask(lanes,cols)
    n=rows*cols
    paid=rows*int(flags.sum())
    if (rows<=0 or paid%8 or middle is None or len(middle)*8!=n+paid
            or (terminal is not None and len(terminal)*8!=n-paid)):
        raise ValueError("missing or malformed refinement stage")
    bits=lambda v:np.unpackbits(np.frombuffer(v,"u1"),bitorder="little")
    code=2*bits(middle[:n//8]).reshape(shape)
    if terminal is None:
        mid=code.astype("f4")+.5
        mid[:,flags]=code[:,flags]+bits(middle[n//8:]).reshape(rows,-1)
        return mid
    code[:,flags]+=bits(middle[n//8:]).reshape(rows,-1)
    code[:,~flags]+=bits(terminal).reshape(rows,-1)
    return code
