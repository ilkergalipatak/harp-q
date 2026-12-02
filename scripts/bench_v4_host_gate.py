"""Paired placement clocks on real Mistral gate packets; no dense weights, model or new text."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
from time import perf_counter_ns as now

import numpy as np

from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.b1_reader import Reader, cost
from harpq.integrity import sha256_file
from harpq.w4_activation import CATALOG, replacement

BANK = '8e6085ea9ff4e54179940d8bc6b96eeaf41ad8826d4380e862524ab7f6c2b6ea'
KERNEL = 'da3c18c2360f4e352780679e7f878372da42729a2479cfb08028c44ed175cfc8'
CRC = '5d918c6f7dbe6fb10d82e1fd1de70ff8cf00abf8c6697e18f64757239513e51c'
WITNESS = 'a83a90e4446e539c2caef480f5337dfb0234becd5661a2943b000cb3633b3df1'
GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
RAM = {2:369793536, 4:2084683776}
R, C, B = 14336, 4096, 32116224
P, I, Z = ct.c_void_p, ct.c_int, ct.c_size_t


def pin(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f'wrong identity: {path.name}')
    return path


def function(lib, name, args):
    f = getattr(lib, name)
    f.argtypes, f.restype = args, I
    return f


def check(rc):
    if rc:
        raise RuntimeError(f'native/CUDA status {rc}')


class Runtime:
    def __init__(self):
        rt = ct.CDLL('libcudart.so.12')
        self.malloc = function(rt, 'cudaMalloc', [ct.POINTER(P), Z])
        self.pinned = function(rt, 'cudaHostAlloc', [ct.POINTER(P), Z, I])
        self.memcpy = function(rt, 'cudaMemcpyAsync', [P, P, Z, I, P])
        self.barrier = function(rt, 'cudaStreamSynchronize', [P])

    def alloc(self, n, device=False):
        ptr = P()
        check(self.malloc(ct.byref(ptr), n) if device else self.pinned(ct.byref(ptr), n, 0))
        if device:
            return ptr.value
        return np.ctypeslib.as_array((ct.c_ubyte*n).from_address(ptr.value))

    def sync(self):
        check(self.barrier(None))

    def copy(self, dst, src, size, kind):
        check(self.memcpy(dst, src, size, kind, None))


def relative(x, y):
    x, y = x.astype('f8'), y.astype('f8')
    return float(np.linalg.norm(x-y) / max(np.linalg.norm(y), 1e-30))


def run(a):
    cg = cgroup(a.gib)
    idle = wsl.check_idle(GPU)
    wsl.verify_cuda_mask(GPU)
    n = min(32, RAM[a.gib]//B)
    rt = Runtime()
    crc = ct.CDLL(str(pin(a.crc, CRC))).hq_crc32c
    crc.argtypes, crc.restype = [ct.c_char_p, Z], ct.c_uint32
    checksum = lambda b: crc(b, len(b))
    if checksum(b'123456789') != 0xe3069283:
        raise ValueError('bad CRC32C')
    cpu = function(ct.CDLL(str(a.cpu)), 'hq_b1_host_gate', [P,Z,P,P,I,I,I])
    cuda = function(ct.CDLL(str(pin(a.kernel, KERNEL))), 'hq_b1_project', [P,Z,P,P,I,I,I,I,I,P])
    old = json.loads(pin(a.bank/'manifest.json', BANK).read_bytes())['matrices']
    variants = json.loads(pin(a.fit, CATALOG).read_bytes())['matrices']
    meta = replacement(old, variants, 'diag')
    names = [f'model.layers.{j}.mlp.gate_proj' for j in range(n)]
    reader = Reader(a.bank, {k:meta[k] for k in names}, 't', checksum)
    weights = rt.alloc(n*B).reshape(n,B)
    admission = []
    try:
        for j,k in enumerate(names):
            rec = reader.load(k, 2, weights[j])
            if meta[k]['shape'] != [R,C] or rec != (2,*cost(meta[k],'t',2)) or rec[-1] != B:
                raise ValueError('wrong gate admission')
            admission.append(rec)
    finally:
        reader.close()
    dx, dy, dp = rt.alloc(4*C*n,True), rt.alloc(4*R,True), rt.alloc(B,True)
    x, y = rt.alloc(4*C).view('f4'), rt.alloc(4*R).view('f4')
    with np.load(pin(a.witness,WITNESS), allow_pickle=False) as z:
        gold = [z[f'L{j:02}_gate'] for j in range(n)]
        for j in range(n):
            x[:] = z[f'L{j:02}_x']
            rt.copy(dx+4*C*j, x.ctypes.data, 4*C, 1)
            rt.sync()
    wp = [v.ctypes.data for v in weights]
    xp, yp = x.ctypes.data, y.ctypes.data

    def project(j, arm, threads):
        if arm=='gpu':
            rt.copy(dp, wp[j], B, 1)
            check(cuda(dp,B,dx+4*C*j,dy,R,C,2,2,1,None))
        else:
            rt.copy(xp, dx+4*C*j, 4*C, 2)
            rt.sync()
            check(cpu(wp[j], B, xp, yp, R, C, threads))
            rt.copy(dy, yp, 4*R, 1)
        rt.sync()

    def fetch():
        rt.copy(yp,dy,4*R,2)
        rt.sync()
        return y.copy()

    errors = []
    silu = lambda v: v / (1+np.exp(-v.astype('f8')))
    for j in range(n):
        project(j,'gpu',8)
        g = fetch()
        project(j,'cpu',8)
        h = fetch()
        project(j,'cpu',16)
        h16 = fetch()
        errs = [relative(h,g), relative(silu(h),gold[j]), relative(silu(g),gold[j]),
                relative(h16,g), relative(silu(h16),gold[j])]
        if not np.isfinite(errs).all() or max(errs)>2e-5:
            raise ValueError(f'layer {j} parity failed: {errs}')
        errors.append(errs)

    clocks = []
    for threads in (8,16):
        for pair in range(-2,12):
            for arm in (('cpu','gpu') if pair%2==0 else ('gpu','cpu')):
                start = now()
                for j in range(n):
                    project(j,arm,threads)
                elapsed = now()-start
                clocks.append([threads,pair,arm,elapsed])
    # Untimed relative to primary pairs: serialized individual service components.
    # Per-layer sums need not add to the paired wall clock.
    breakdown = []
    for _ in range(3):
        parts = [0]*5
        for j in range(n):
            t = now(); rt.copy(dp,wp[j],B,1); rt.sync(); u = now()
            check(cuda(dp,B,dx+4*C*j,dy,R,C,2,2,1,None)); rt.sync(); v = now()
            rt.copy(xp,dx+4*C*j,4*C,2); rt.sync(); w = now()
            check(cpu(wp[j],B,xp,yp,R,C,8)); h = now()
            rt.copy(dy,yp,4*R,1); rt.sync(); k = now()
            for i,dt in enumerate((u-t,v-u,w-v,h-w,k-h)):
                parts[i] += dt
        breakdown.append(parts)
    rec = dict(format='v4-host-gate-1',gpu=GPU,idle=idle,scope=cg.name,gib=a.gib,
               pool=RAM[a.gib],layers=n,host_peak=int((cg/'memory.peak').read_text()),
               events=(cg/'memory.events').read_text(),admission=admission,errors=errors,
               clocks=clocks,breakdown=breakdown,pins=[BANK,CATALOG,KERNEL,CRC,WITNESS,sha256_file(a.cpu)],
               device_payload_bytes=B+4*C*n+4*R,host_weight_bytes=n*B,
               bytes_per_pass={'gpu_h2d':n*B,'cpu_h2d':n*4*R,'cpu_d2h':n*4*C},
               affinity=sorted(os.sched_getaffinity(0)))
    with a.out.open('x') as out:
        json.dump(rec,out,sort_keys=True,allow_nan=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('gib',type=int,choices=(2,4))
    for key in ('bank','fit','witness','kernel','cpu','crc','out'):
        p.add_argument(key,type=Path)
    args=p.parse_args()
    with wsl.gpu_lock(GPU):
        run(args)
