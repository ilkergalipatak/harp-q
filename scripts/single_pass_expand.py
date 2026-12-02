"""WSL GPU-0 packed gate/up -> existing FP32 buffer, without an intermediate matrix.

One launch per eight paired stripes (sixteen role stripes). All offsets
are specific to the registered Mistral-7B v0.1 experiment, not a public
general-purpose quantization API. No GEMV or GEMM in this kernel.
"""
import time

import torch
import triton
import triton.language as tl

from clock_three_bit_decode import to_gpu
from harpq.protected_lanes import lane_ranks


@triton.jit
def _emit(src, mid, tail, rank, dst, arm: tl.constexpr, has_tail: tl.constexpr, block: tl.constexpr):
    linear = tl.program_id(0)*block + tl.arange(0, block)
    role_stripe, i = linear//524288, linear%524288
    sb, g, lane = i//256, (i//32)%8, i%32
    if arm == 4 or arm == 5:  # Native Q4_K; optionally reproduce learned middle.
        header = src + role_stripe*294912 + 144*sb
        pair = tl.load(header+16+(g//2)*32+lane).to(tl.int32)
        q = (pair >> (4*(g%2))) & 15
        if arm == 5:
            r = tl.load(rank+i%4096)
            q = tl.where(r>=0, q.to(tl.float32), (q&14).to(tl.float32)+0.5)
    elif arm == 3:  # Static three planes, one midpoint reconstruction.
        stripe = src + role_stripe*229376
        header = stripe + 16*sb
        plane = stripe + 32768 + i//8
        b0 = (tl.load(plane).to(tl.int32) >> (i%8)) & 1
        b1 = (tl.load(plane+65536).to(tl.int32) >> (i%8)) & 1
        b2 = (tl.load(plane+131072).to(tl.int32) >> (i%8)) & 1
        q = (2*b0+4*b1+8*b2).to(tl.float32)+0.5
    else:  # HQLAN learned middle has two protected channels in each 32.
        stripe = src + role_stripe*163840
        header = stripe + 16*sb
        high = tl.load(stripe+32768+64*sb+(g//2)*16+lane//2).to(tl.int32)
        high = (high >> (2*(lane%2)+4*(g%2))) & 3
        m = mid + role_stripe*69632
        nextbit = (tl.load(m+i//8).to(tl.int32) >> (i%8)) & 1
        r = tl.load(rank+i%4096).to(tl.int32)
        row = i//4096
        pos = row*256 + tl.maximum(r, 0)
        paid = (tl.load(m+65536+pos//8).to(tl.int32) >> (pos%8)) & 1
        if has_tail:
            other = row*3840 + tl.maximum(-1-r, 0)
            fallback = (tl.load(tail+role_stripe*61440+other//8).to(tl.int32) >> (other%8)) & 1
        else:
            fallback = 0.5
        q = 4*high + 2*nextbit + tl.where(r>=0, paid, fallback)

    a = tl.load(header+4+g%4).to(tl.int32)
    b = tl.load(header+8+g%4).to(tl.int32)
    c = tl.load(header+12+g%4).to(tl.int32)
    scale = tl.where(g<4, a&63, (c&15)|((a>>2)&48))
    minimum = tl.where(g<4, b&63, (c>>4)|((b>>2)&48))
    f16 = header.to(tl.pointer_type(tl.float16))
    step = tl.load(f16).to(tl.float32)*scale
    offset = tl.load(f16+1).to(tl.float32)*minimum
    # Destination is a view starting at this group's first gate row;
    # the up matrix starts exactly 14336*4096 floats after the gate.
    dest = (role_stripe%2)*58720256 + (role_stripe//2)*524288 + i
    tl.store(dst+dest, step*q.to(tl.float32)-offset)


def engine_type(base):
    class Single(base):
        def __init__(self, arm):
            super().__init__(arm)
            if self.arm == "resident":
                start = time.perf_counter_ns()
                self.ranks = [torch.as_tensor(lane_ranks(v, 4096), device="cuda") for v in self.source.lanes]
                torch.cuda.synchronize()
                self.fill_ns += time.perf_counter_ns()-start

        def fill(self, i):
            self.visits.append(i)
            for j in range(0, 112, 8):
                row = 112*i+j
                has_tail = self.arm == "resident" and i%2 == 0
                if self.arm == "resident":
                    x, m = (to_gpu(self.source.read(k, row)) for k in (0, 1))
                    y = self.source.tail[i//2, j:j+8] if has_tail else x
                    rank, kind = self.ranks[i], 0
                else:
                    x = self.source.at(row)
                    m = y = rank = x
                    kind = 4 if self.arm == "four" else 3
                _emit[(8192,)](x, m, y, rank, self.w[0, 128*j], kind, has_tail, 1024,
                               enable_fp_fusion=False)
    return Single
