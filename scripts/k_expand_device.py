"""Opt-in cold projection expander. Single-token kernels and prefix admission are unchanged."""
import ctypes
import torch
from harpq.k_anchor import WIDTH


class PackedExpand:
    def __init__(self,lib):
        self.lib=ctypes.CDLL(str(lib));self.fn=self.lib.hq_k_expand
        self.fn.argtypes=[ctypes.c_int]*4+[ctypes.c_void_p]*5
        self.fn.restype=ctypes.c_int

    def __call__(self,kind,planes,rows,cols):
        widths=WIDTH.get(kind,())
        if (not 0<len(planes)<=len(widths) or not 0<rows<=65536 or rows%128
                or not 0<cols<=65536 or cols%256):raise ValueError("invalid expansion geometry")
        dev=planes[0].device;n=rows*(cols//256)
        if dev.type!="cuda" or any(p.device!=dev or p.dtype!=torch.uint8 or
                p.shape!=(n,w) or not p.is_contiguous() for p,w in zip(planes,widths)):
            raise ValueError("invalid progressive plane")
        with torch.cuda.device(dev):
            stream=torch.cuda.current_stream(dev);out=torch.empty((rows,cols),device=dev,dtype=torch.float32)
            ptrs=[p.data_ptr() for p in planes]+[None]*(3-len(planes))
            rc=self.fn(4 if kind=="Q4_K" else 6,len(planes),rows,cols,*ptrs,out.data_ptr(),stream.cuda_stream)
            if rc:raise RuntimeError(f"packed expand kernel launch failed: {rc}")
            for p in planes:p.record_stream(stream)
            return out


def install(engine,lib,clock=None):
    op=PackedExpand(lib);original=engine.matrix;engine.expanded=[]
    def matrix(name,depth,certify=False,*,row_offset=None):
        if certify or row_offset is not None or not name.startswith("blk."):
            return original(name,depth,certify,row_offset=row_offset)
        m=engine.index[name];planes=engine.planes(name,depth)
        if clock is not None:clock.start(name,len(planes))
        out=op(m["kind"],planes,*m["shape"])
        if clock is not None:clock.expanded()
        engine.dense_keys.append(name);engine.expanded.append([name,len(planes)])
        return out
    engine.matrix=matrix
