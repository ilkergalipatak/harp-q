"""HQKA0001 single-token bridge; never concatenates packets or expands a matrix."""
import ctypes

import torch
from harpq.k_anchor import WIDTH
from k_cache_device import Resident


class PackedProject:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        fn = self.library.hq_k_project
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6
        fn.restype = ctypes.c_int
        self.fn = fn

    def __call__(self, kind, planes, rows, cols, x):
        widths = WIDTH.get(kind, ())
        if (not 1 <= len(planes) <= len(widths) or not 0 < rows <= 65536 or rows % 128
                or not 0 < cols <= 65536 or cols % 256 or x.dtype != torch.float32
                or not x.is_cuda or not x.is_contiguous() or not x.ndim or x.shape[-1] != cols
                or x.numel() != cols):
            raise ValueError("invalid packed GEMV geometry or input")
        blocks = rows * (cols // 256)
        for plane, width in zip(planes, widths):
            if (plane.device != x.device or plane.dtype != torch.uint8 or not plane.is_contiguous()
                    or plane.shape != (blocks, width)):
                raise ValueError("invalid packed GEMV plane")
        with torch.cuda.device(x.device):
            y = x.new_empty((*x.shape[:-1], rows))
            stream = torch.cuda.current_stream(x.device)
            ptrs = [p.data_ptr() for p in planes] + [None] * (3 - len(planes))
            rc = self.fn(4 if kind == "Q4_K" else 6, len(planes), rows, cols, *ptrs,
                         x.data_ptr(), y.data_ptr(), stream.cuda_stream)
            if rc:
                raise RuntimeError(f"packed K CUDA launch failed: {rc}")
            for tensor in (*planes, x):
                tensor.record_stream(stream)
            return y


class FusedResident(Resident):
    def __init__(self, *args, library, **kwargs):
        super().__init__(*args, **kwargs)
        self.project = PackedProject(library)

    def reset(self):
        super().reset()
        self.fused_keys = []
        self.dense_keys = []

    def matrix(self, name, depth, *args, **kwargs):
        self.dense_keys.append(name)
        return super().matrix(name, depth, *args, **kwargs)

    def linear(self, name, x, arm):
        if x.numel() != x.shape[-1]:
            return super().linear(name, x, arm)
        key = self.mapping[name]
        m = self.index[key]
        depth = len(WIDTH[m["kind"]]) if arm == "full" else 2
        parts = self.planes(key, depth)
        y = self.project(m["kind"], parts, *m["shape"], x.contiguous())
        self.fused_keys.append(key)
        if ".attn_q." in key or ".attn_k." in key:
            return y.reshape(*y.shape[:-1], -1, 64, 2).transpose(-1, -2).reshape_as(y)
        return y
