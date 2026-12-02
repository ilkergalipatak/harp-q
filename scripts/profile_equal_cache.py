"""Diagnostic source/expansion sweep, not token latency. Run in the eager EQ."""
import argparse
import os
import time
from unittest.mock import patch

import torch

import score_gguf_control as g
from budget_scope import read_bytes
from clock_equal_cache import Execution, admit, validate_identity, write
from clock_three_bit_decode import three, to_gpu
from equal_cache_source import four
from harpq.equal_cache_clock import BILLS, MIB
from harpq.mixtral_wsl import gpu_lock
from run_protected_lanes import weights


def profile(arm):
    key = validate_identity(Execution)
    cg, idle = admit()
    e = Execution(arm)
    real_read = os.preadv
    rows = []
    direct_ns = 0

    def timed_read(*args):
        nonlocal direct_ns
        stamp = time.perf_counter_ns()
        n = real_read(*args)
        direct_ns += time.perf_counter_ns()-stamp
        return n

    for it in range(3):
        src_ns = decode_ns = direct_ns = 0
        before, n0 = e.total, e.calls
        torch.cuda.synchronize()
        io = read_bytes()
        with patch.object(os, "preadv", timed_read):
            for i in range(32):
                for j in range(0, 112, 8):
                    row = 112*i+j
                    start = time.perf_counter_ns()
                    if arm == "resident":
                        a, m = [to_gpu(e.source.read(k, row)) for k in (0, 1)]
                    else:
                        x = e.source.at(row)
                    torch.cuda.synchronize()
                    mid = time.perf_counter_ns()
                    if arm == "resident":
                        y = None if i%2 else e.source.tail[i//2, j:j+8]
                        z = weights(a, m, e.flags[i], tail=y)
                    else:
                        z = (three if arm == "three" else four)(x)
                    e.w[:, 128*j:128*(j+8)].copy_(z.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096))
                    torch.cuda.synchronize()
                    src_ns += mid-start
                    decode_ns += time.perf_counter_ns()-mid
        guest, paid, calls = read_bytes()-io, e.total-before, e.calls-n0
        assert (paid, calls) == (BILLS[arm][0]*MIB, BILLS[arm][1]) and (not it or guest == paid)
        assert 0 < direct_ns < src_ns and decode_ns > 0
        rows.append([it, src_ns, decode_ns, direct_ns, paid, calls, guest])
    write(f"probe.{arm}.json", dict(arm=arm, scope=cg.name, gpu=g.GPU, idle=idle,
          host=int((cg/"memory.peak").read_text()), device=torch.cuda.max_memory_reserved(),
          events=(cg/"memory.events").read_text(), cache=e.cold, rows=rows, identity=key))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=BILLS)
    with gpu_lock(g.GPU), torch.inference_mode():
        profile(parser.parse_args().arm)
