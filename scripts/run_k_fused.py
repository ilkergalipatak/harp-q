"""Same real K-residency experiment, paired over the single-token compute path."""
import argparse
from pathlib import Path
from harpq.integrity import sha256_file
from k_fused_device import FusedResident, Resident
from run_k_cache import Monitor, run, wsl, GPU


class CountDense(Resident):
    def reset(self):
        super().reset()
        self.fused_keys, self.dense_keys = [], []

    def matrix(self, name, depth, *args, **kwargs):
        self.dense_keys.append(name)
        return super().matrix(name, depth, *args, **kwargs)


class PathMonitor(Monitor):
    engine = None

    def scope(self):
        s = super().scope()
        if self.engine is not None:
            s.update(kernel=self.digest, dense=self.engine.dense_keys.copy(),
                     fused=self.engine.fused_keys.copy())
        return s


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for n in ('parent','packs','cert','cal','lib','out'):
        p.add_argument(n, type=Path)
    p.add_argument('hidden', nargs=3, type=Path)
    p.add_argument('--gib', type=int, choices=(2,4), required=True)
    p.add_argument('--row', type=int, choices=(0,1), required=True)
    p.add_argument('--path', choices=('dense','fused'), required=True)
    p.add_argument('--kernel', type=Path, required=True)
    p.add_argument('--long', action='store_true', help='32 steps with spare-RAM slots')
    a = p.parse_args()
    a.mode, a.extra = 'packed', 800
    a.horizon = 32 if a.long else 4
    monitor = PathMonitor(a.gib)
    monitor.digest = sha256_file(a.kernel)

    def factory(*args):
        opts = dict(ram={2:384, 4:2304}[a.gib]*2**20, gpu=512*2**20, extra=800*2**20,
                    tail_ram=(512 if a.long else 0)*2**20)
        monitor.engine = (FusedResident(*args, library=a.kernel, **opts) if a.path == 'fused'
                          else CountDense(*args, **opts))
        return monitor.engine

    with wsl.gpu_lock(GPU):
        run(a, factory, monitor)
