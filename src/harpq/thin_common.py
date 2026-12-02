"""Authenticate independently addressable extents of the lossless common bank."""
from hashlib import sha256


def extents(rows, total, *, alignment=4096):
    if type(alignment) is not int or alignment<=0 or alignment & (alignment-1):
        raise ValueError("invalid direct alignment")
    result = {}
    end = 0
    for name,(off,dtype,packed,kind,shape) in sorted(rows.items(),key=lambda item:item[1][0]):
        if not shape or any(type(v) is not int or v<=0 for v in shape):
            raise ValueError("invalid tensor dimensions")
        if kind=="F32" and dtype=="<f4" and len(shape)==1 and packed==shape:
            size=shape[0]*4
        elif kind in ("Q4_K","Q6_K") and dtype=="|u1" and len(shape)==2 and not shape[1]%256:
            stride=shape[1]//256*(144 if kind=="Q4_K" else 210)
            if packed!=[shape[0],stride]:
                raise ValueError("invalid K block strides")
            size=shape[0]*stride
        else:
            raise ValueError("unsupported common tensor")
        if type(off) is not int or off!=end or off%alignment or size%alignment:
            raise ValueError("non-contiguous or unaligned common extent")
        result[name]=(off,size)
        end+=size
    if not result or end!=total:
        raise ValueError("incomplete common inventory")
    return result


def certify(path, catalog, expected):
    """Offline only: one bounded pass, bind all row hashes to the original bank."""
    whole=sha256()
    seals={}
    with path.open("rb") as src:
        for name,(off,size) in sorted(catalog.items(),key=lambda item:item[1][0]):
            if src.tell()!=off:
                raise ValueError("invalid source offset")
            row=sha256()
            left=size
            while left:
                chunk=src.read(min(left,1<<20))
                if not chunk:
                    raise OSError("truncated common bank")
                row.update(chunk)
                whole.update(chunk)
                left-=len(chunk)
            seals[name]=row.hexdigest()
        if src.read(1) or whole.hexdigest()!=expected:
            raise ValueError("unexpected common bank")
    return seals


def checked_read(read_into, buffer, extent, seal):
    off,size=extent
    view=memoryview(buffer)[:size]
    if view.nbytes!=size or read_into(off,view)!=size:
        raise OSError("short direct common read")
    if sha256(view).hexdigest()!=seal:
        raise ValueError("corrupt common extent")
    return view
