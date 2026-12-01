"""Opt-in CUDA bridge for admitted HQGT payloads; no reinterpretation by HQRA."""
import ctypes as ct
import torch


class GateProjection:
    def __init__(self, library):
        self.lib = ct.CDLL(str(library.resolve()))
        self.call = self.lib.hq_gate_table_project
        self.call.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,
                              ct.c_void_p,ct.c_void_p,*([ct.c_int]*4),ct.c_void_p]
        self.call.restype = ct.c_int

    def __call__(self, data, table, x, rows, depth):
        if (not torch.is_inference_mode_enabled() or not data.is_cuda or
            data.device.index != torch.cuda.current_device() or data.device != x.device or
            data.dtype != torch.uint8 or data.ndim != 1 or not data.is_contiguous() or
            x.dtype != torch.float32 or x.ndim != 2 or not x.is_contiguous() or
            type(depth) != int or depth not in (1,2,3,4) or type(rows) != int or
            rows not in range(128,65537,128) or (table is None) != (depth < 3)):
            raise ValueError('expected an admitted compact projection and matching CUDA inputs')
        if table is not None and (table.device != data.device or table.dtype != torch.float16 or
                table.shape != (160,) or not table.is_contiguous()):
            raise ValueError('expected exactly one compact FP16 gate table')
        y = x.new_empty((len(x),rows))
        rc = self.call(data.data_ptr(), data.numel(), table.data_ptr() if table is not None else None,
                       320 if table is not None else 0, x.data_ptr(), y.data_ptr(), rows,
                       x.shape[1], depth, len(x), torch.cuda.current_stream(data.device).cuda_stream)
        if rc: raise RuntimeError(f'HQGT CUDA projection failed: {rc}')
        return y
