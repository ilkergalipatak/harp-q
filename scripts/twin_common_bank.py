"""A lossless 227-tensor source, shared by both clocks, with no gate/up bytes."""
import ctypes as ct
import json
from types import SimpleNamespace

import gguf
import numpy as np

import score_gguf_control as g
from budget_scope import cgroup
from clock_three_bit_decode import env
from harpq.integrity import sha256_file as digest

COMMON = "f2928a17220bdb9fc3cce30a9f23cc9374872c270e48ff60cbde043390d9e303"


def common_specs():
    return ((name, v) for name, v in sorted(g.layout().items())
            if not name.endswith(("mlp.gate_proj", "mlp.up_proj")))


def pack_common():
    cgroup(4)
    root, src = env("TWIN"), env("G")
    assert digest(src) == g.GG
    ts = {t.name:t for t in gguf.GGUFReader(str(src)).tensors}
    rows = {}
    with (root/"common.pack").open("xb") as out:
        for _, (name, shape, _) in common_specs():
            t = ts[name]
            assert tuple(t.shape[::-1]) == shape and t.data.flags.c_contiguous
            rows[name] = [out.tell(), t.data.dtype.str, list(t.data.shape), t.tensor_type.name, list(shape)]
            out.write(memoryview(t.data).cast("B"))
        size = out.tell()
    assert len(rows) == 227 and size == 2253774848
    with (root/"common.json").open("x") as f:
        json.dump(dict(source=g.GG, pack=digest(root/"common.pack"), size=size, rows=rows), f, sort_keys=True)
    assert digest(root/"common.json") == COMMON


class Common(g.Weights):
    """Reuse the already verified native/vendor decoder, never open the source GGUF."""
    def __init__(self, unused_source, lib):
        root = env("TWIN")
        index, pack = root/"common.json", root/"common.pack"
        assert digest(index) == COMMON
        meta = json.loads(index.read_bytes())
        assert meta["source"] == g.GG and digest(pack) == meta["pack"] and digest(lib) == g.LIB
        self.spec, self.ts, self.audit = g.layout(), {}, {}
        pos = 0
        for _, (name, shape, _) in common_specs():
            off, dt, sh, kind, orig = meta["rows"][name]
            assert pos == off and list(shape) == orig
            a = np.memmap(pack, mode="r", dtype=dt, shape=tuple(sh), offset=off)
            self.ts[name] = SimpleNamespace(data=a, shape=orig[::-1], tensor_type=SimpleNamespace(name=kind))
            pos += a.nbytes
        assert pos == meta["size"] == pack.stat().st_size and len(self.ts) == len(meta["rows"]) == 227
        self.lib = ct.CDLL(str(lib))
        for k in ("q4", "q6"):
            fn = getattr(self.lib, "dequantize_row_"+k+"_K")
            fn.argtypes, fn.restype = (ct.c_void_p, ct.c_void_p, ct.c_int64), None
