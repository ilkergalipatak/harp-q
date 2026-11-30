"""Single frozen K request, fresh process, native fused or dense replay, no other model visible."""
import argparse
from pathlib import Path

from harpq.k_requests import KERNEL
from harpq.k_witness import WitnessReader
from k_lookahead_device import AheadResident
from run_k_fused import CountDense, GPU, PathMonitor, run, sha256_file, wsl


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("parent","packs","cert","cal","lib","out","kernel"):
        p.add_argument(n, type=Path)
    p.add_argument("hidden", nargs=3, type=Path)
    p.add_argument("--arm", choices=("dense","ahead"), required=True)
    p.add_argument("--gib", type=int, choices=(2,4), required=True)
    p.add_argument("--row", type=int, choices=range(4), required=True)
    p.add_argument("--fresh-history", choices=("own","common"), required=True)
    a = p.parse_args()
    if sha256_file(a.kernel) != KERNEL:
        raise ValueError("different kernel")
    a.mode, a.extra, a.horizon = "packed", 800, 8
    mon = PathMonitor(a.gib)
    mon.digest = KERNEL

    def factory(*args):
        opts = dict(ram={2:384,4:2304}[a.gib]<<20, gpu=512<<20, extra=800<<20, tail_ram=512<<20)
        if a.arm == "dense":
            mon.engine = CountDense(*args, **opts)
        else:
            mon.engine = AheadResident(*args, **opts, library=a.kernel, reader_type=WitnessReader)
            mon.engine.reader.select(mon.engine.reader.index.keys() - mon.engine.slots.keys())
        return mon.engine

    try:
        with wsl.gpu_lock(GPU):
            run(a, factory, mon)
    finally:
        if mon.engine is not None and a.arm == "ahead":
            mon.engine.ahead.close()
            mon.engine.reader.close()
