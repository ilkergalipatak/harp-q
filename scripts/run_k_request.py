"""Single frozen K request, fresh process, native fused or dense replay, no other model visible."""
import argparse
from pathlib import Path

from harpq.k_requests import KERNEL
from harpq.k_witness import WitnessReader
from k_lookahead_device import AheadResident
from run_k_fused import CountDense, GPU, PathMonitor, run, sha256_file, wsl


class TransferMonitor(PathMonitor):
    def scope(self):
        s=super().scope()
        if self.engine is not None and hasattr(self.engine,"ring"):
            s["transfer"]=self.engine.stats()
        return s


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("parent","packs","cert","cal","lib","out","kernel"):
        p.add_argument(n, type=Path)
    p.add_argument("hidden", nargs=3, type=Path)
    p.add_argument("--arm", choices=("dense","ahead","pair","timeline","same","same-time","host-fp32","host-q8","host-q8x2"), required=True)
    p.add_argument("--host-lib", type=Path)
    p.add_argument("--host-sha")
    p.add_argument("--gib", type=int, choices=(2,4), required=True)
    p.add_argument("--row", type=int, choices=range(4), required=True)
    p.add_argument("--fresh-history", choices=("own","common"), required=True)
    p.add_argument("--wire",action="store_true",help="consume and emit the existing live-token wire protocol")
    p.add_argument("--fused-head",action="store_true",help="use the sealed K kernel for the single-vector vocabulary head")
    p.add_argument("--stall-trace",action="store_true",help="record frame-service and future-wait intervals")
    p.add_argument("--window",action="store_true",help="two pending disk bundles from this declared dense token")
    a = p.parse_args()
    if ((a.stall_trace or a.window) and not (a.fused_head and a.arm=="host-q8x2")) or (a.stall_trace and a.window):
        p.error("use one diagnostic with the corrected host and fused head")
    if a.fused_head and a.arm not in ("pair","host-q8x2"):
        raise ValueError("head trial requires the certified pair or corrected host path")
    if sha256_file(a.kernel) != KERNEL:
        raise ValueError("different kernel")
    a.mode, a.extra, a.horizon = "packed", 800, 8
    staged=a.arm not in ("dense","ahead")
    mon = TransferMonitor(a.gib) if staged else PathMonitor(a.gib)
    mon.digest = KERNEL

    def factory(*args):
        opts = dict(ram={2:384,4:2304}[a.gib]<<20, gpu=512<<20, extra=800<<20, tail_ram=512<<20)
        if a.arm == "dense":
            mon.engine = CountDense(*args, **opts)
        else:
            cls=AheadResident
            if staged:
                from k_transfer_device import TransferResident
                cls=TransferResident
                opts["timeline"]=a.arm in ("timeline","same-time")
                opts["shared_stream"]=a.arm in ("same","same-time")
                if a.arm.startswith("host-"):
                    from k_host_device import HostResident
                    cls=HostResident
                    if a.stall_trace:
                        from k_stall_device import StallResident
                        cls=StallResident
                        opts["timeline"]=True
                    if a.window:
                        from k_window_device import WindowResident
                        cls=WindowResident
                    opts.update(host_lib=a.host_lib,host_sha=a.host_sha,host_mode=a.arm[5:])
            mon.engine = cls(*args, **opts, library=a.kernel, reader_type=WitnessReader)
            mon.engine.reader.select(mon.engine.reader.index.keys() - mon.engine.slots.keys())
        return mon.engine

    try:
        with wsl.gpu_lock(GPU):
            run(a, factory, mon)
    finally:
        if mon.engine is not None and a.arm != "dense":
            if getattr(mon.engine,"ring",None) is not None:mon.engine.ring.close()
            mon.engine.ahead.close()
            mon.engine.reader.close()
