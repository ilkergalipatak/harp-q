"""Private, inference-only bridge. Importing the portable package does not import torch."""
import ctypes as ct
from pathlib import Path
from threading import get_ident

FIELDS = ('effective stop requests gpu_hits ram_hits ssd_logical ssd_physical weight_h2d '
          'status_d2h gpu_evictions ram_evictions gpu_reserved ram_reserved host_slot gpu_slot '
          'device_workspace host_metadata activation_h2d activation_d2h chunks discarded bookkeeping').split()


def checked(error):
    if error: raise RuntimeError(error.decode('utf8',errors='replace'))


def _opening(gpu,ram,*,selective_base,compact_ram,reuse_stage_source,extent_reads,trusted_demand_sha256,second_ram):
    pin=trusted_demand_sha256
    if second_ram and not (compact_ram and pin is not None and extent_reads and reuse_stage_source):
        raise ValueError('second stage RAM needs verified demand extents and compact RAM')
    if extent_reads and (not reuse_stage_source or (not selective_base and (gpu or ram))):
        raise ValueError('extent reads need a reused stage source and static or zero cache')
    if compact_ram and (not selective_base or ram<=0):
        raise ValueError('compact RAM needs selective base and nonzero RAM retention')
    if pin is not None and (not reuse_stage_source or (not extent_reads and selective_base)
            or not isinstance(pin,str) or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin)):
        raise ValueError('demand mode needs a supported reused source and an external lowercase SHA-256')
    if not reuse_stage_source:
        return ('hq_open_compact_base' if compact_ram else 'hq_open_selective_base' if selective_base else 'hq_open'),()
    layout=3 if second_ram else 2 if compact_ram else int(selective_base)
    if pin is not None:
        return ('hq_open_demand_extent_source' if extent_reads else 'hq_open_demand_stage_source'),(layout,pin.encode('ascii'))
    return ('hq_open_extent_source' if extent_reads else 'hq_open_stage_source'),(layout,)


class ProjectionSession:
    def __init__(self, library, root, gpu, ram, *, selective_base=False, compact_ram=False,reuse_stage_source=False,
                 extent_reads=False,trusted_demand_sha256=None,second_ram=False):
        open_name,extras=_opening(gpu,ram,selective_base=selective_base,compact_ram=compact_ram,
            reuse_stage_source=reuse_stage_source,extent_reads=extent_reads,
            trusted_demand_sha256=trusted_demand_sha256,second_ram=second_ram)
        demand=trusted_demand_sha256 is not None
        import torch
        self.device = torch.cuda.current_device()
        torch.empty(1,device=f'cuda:{self.device}')  # Make the primary context current.
        self.owner = get_ident()
        self.lib = ct.CDLL(str(Path(library).resolve()))
        ptr, u64, string = ct.c_void_p, ct.c_uint64, ct.c_char_p
        for name, result, args in (
            (open_name,string,[string,u64,u64,*([ct.c_uint] if extras else []),*([string] if demand else []),ct.POINTER(ptr)]),('hq_close',None,[ptr]),
            ('hq_project',string,[ptr,string,ptr,u64,ptr,u64,ct.c_uint,ptr,ct.POINTER(u64),ct.c_size_t])):
            fn=getattr(self.lib,name); fn.argtypes=args; fn.restype=result
        self.handle=ptr()
        if min(gpu,ram)<0: raise ValueError('negative cache budget')
        checked(getattr(self.lib,open_name)(bytes(Path(root)),gpu,ram,*extras,ct.byref(self.handle)))

    def check_owner(self):
        if get_ident()!=self.owner: raise RuntimeError('foreign projection thread')

    def close(self):
        self.check_owner()
        if self.handle:
            self.lib.hq_close(self.handle)
            self.handle=None

    def __enter__(self): return self
    def __exit__(self,*_): self.close()

    def resident_bytes(self):
        self.check_owner()
        if not self.handle: raise RuntimeError('closed projection session')
        fn=self.lib.hq_occupied
        ptr=ct.POINTER(ct.c_uint64)
        fn.argtypes=[ct.c_void_p,ptr,ptr]; fn.restype=ct.c_char_p
        gpu,ram=ct.c_uint64(),ct.c_uint64()
        checked(fn(self.handle,ct.byref(gpu),ct.byref(ram)))
        return gpu.value,ram.value

    def direct_source_opens(self):
        return self._source_counter('hq_direct_sources')

    def extent_groups(self):
        return self._source_counter('hq_extent_groups')

    def _source_counter(self, name):
        self.check_owner()
        if not self.handle:raise RuntimeError('closed projection session')
        fn=getattr(self.lib,name)
        fn.argtypes=[ct.c_void_p,ct.POINTER(ct.c_uint64)];fn.restype=ct.c_char_p
        count=ct.c_uint64()
        checked(fn(self.handle,ct.byref(count)))
        return count.value

    def project(self, name, x, rows, prefix):
        if x.ndim != 1: raise ValueError('expected one input vector')
        return self._project(name, x, rows, prefix, False)

    def _read_api(self,name,args):
        self.check_owner()
        if not self.handle:raise RuntimeError('closed projection session')
        try:fn=getattr(self.lib,name)
        except AttributeError as e:raise RuntimeError('native library lacks aligned weight read-limit support') from e
        fn.restype=ct.c_char_p;fn.argtypes=[ct.c_void_p,*args]
        return fn

    def aligned_read_quotes(self):
        out=(ct.c_uint64*4)();n=ct.c_size_t()
        fn=self._read_api('hq_read_quotes',[ct.POINTER(ct.c_uint64),ct.c_size_t,ct.POINTER(ct.c_size_t)])
        checked(fn(self.handle,out,len(out),ct.byref(n)))
        if not 1<=n.value<=4:raise RuntimeError('invalid native read quotes')
        return tuple(out[:n.value])

    def begin_read_limit(self,n):
        if type(n) is not int or not 0<=n<1<<64:raise ValueError('read limit exceeds native range')
        checked(self._read_api('hq_begin_read_limit',[ct.c_uint64])(self.handle,n))

    def end_read_limit(self):
        used=ct.c_uint64()
        checked(self._read_api('hq_end_read_limit',[ct.POINTER(ct.c_uint64)])(self.handle,ct.byref(used)))
        return used.value

    def project_rows(self, name, x, rows, prefix):
        if x.ndim != 2 or not 2 <= x.shape[0] <= 8:
            raise ValueError('expected two to eight prompt rows')
        return self._project(name, x, rows, prefix, True)

    def _project(self, name, x, rows, prefix, prefill):
        import torch
        self.check_owner()
        if not self.handle: raise RuntimeError('closed projection session')
        if (not torch.is_inference_mode_enabled() or not x.is_cuda or x.device.index!=self.device or
            torch.cuda.current_device()!=self.device or x.requires_grad or x.dtype!=torch.float32 or
            not x.is_contiguous() or x.is_neg() or x.numel()<1 or
            (x.storage_offset()+x.numel())*4>x.untyped_storage().nbytes() or rows<=0 or not 1<=prefix<=4):
            raise ValueError('expected contiguous CUDA FP32 inference vector and valid geometry/prefix')
        shape=(x.shape[0], rows) if prefill else (rows,)
        y=torch.empty(shape,device=x.device,dtype=x.dtype)
        stats=(ct.c_uint64*len(FIELDS))()
        fn=self.lib.hq_project
        extra=()
        if prefill:
            fn=self.lib.hq_project_rows
            fn.argtypes=[*self.lib.hq_project.argtypes[:7], ct.c_uint, *self.lib.hq_project.argtypes[7:]]
            fn.restype=ct.c_char_p
            extra=(x.shape[0],)
        checked(fn(self.handle,name.encode(),x.data_ptr(),x.numel(),y.data_ptr(),y.numel(),
                   prefix,*extra,torch.cuda.current_stream(x.device).cuda_stream,stats,len(stats)))
        return y,dict(zip(FIELDS,stats,strict=True))
