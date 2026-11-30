"""Native host GEMV over verified split HQKA planes; no filesystem access."""
import ctypes
import numpy as np
from .k_anchor import WIDTH


def eligible(key, host, tokens):
    return (tokens == 1 and key in host and
            key.endswith((".ffn_up.weight", ".ffn_down.weight", ".ffn_gate.weight")))


class HostDot:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        self.lib.hq_host_init.argtypes = []
        self.lib.hq_host_init.restype = None
        self.lib.hq_host_init()
        self.fn = self.lib.hq_host_dot
        self.fn.argtypes = [ctypes.c_int]*5 + [ctypes.c_void_p]*5
        self.fn.restype = ctypes.c_int

    def __call__(self, kind, parts, rows, cols, x, mode):
        widths = WIDTH.get(kind, ())
        if (not 1 <= len(parts) <= len(widths) or mode not in ("fp32", "q8", "q8x2") or
                not 0 < cols <= 16384 or cols % 256 or not 0 < rows <= 65536 or
                x.shape != (cols,) or x.dtype != np.float32 or not x.flags.c_contiguous):
            raise ValueError("bad host GEMV input")
        planes = [np.frombuffer(p, "u1") for p in parts]
        if any(p.size != rows*(cols//256)*w for p,w in zip(planes,widths)):
            raise ValueError("bad host plane size")
        ptrs = [p.ctypes.data for p in planes] + [None]*(3-len(parts))
        y = np.empty(rows, "f")
        rc = self.fn(4 if kind=="Q4_K" else 6, len(parts), rows, cols, ("fp32","q8","q8x2").index(mode),
                     *ptrs, x.ctypes.data, y.ctypes.data)
        if rc:
            raise RuntimeError(f"native host K dot failed: {rc}")
        return y
