"""Read-only MPS control queries plus one bounded CUDA allocation witness in this probe client."""
import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import platform
import stat
import subprocess

from budget_scope import cgroup,witness
from harpq.anchor_mps import client_limit,native_only
from harpq.mixtral_wsl import full_gpu,verify_cuda_mask


def verify(gib):
    native_only(platform.system(),platform.release())
    cg=cgroup(gib);gpu=full_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    pipe=Path(os.environ['CUDA_MPS_PIPE_DIRECTORY'])
    if (not pipe.is_absolute() or pipe.is_symlink() or pipe.resolve()==Path('/tmp/nvidia-mps')
            or not pipe.is_dir() or pipe.stat().st_uid!=os.getuid() or stat.S_IMODE(pipe.stat().st_mode)!=0o700):
        raise ValueError('a dedicated owner-only pipe directory is required')
    actual=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid,name',
                                    '--format=csv,noheader'],text=True,timeout=8).strip().split(', ')
    if actual!=[gpu,'NVIDIA GeForce RTX 4090']:raise ValueError('not the selected physical GPU 0')
    def query(cmd):
        return subprocess.check_output(['nvidia-cuda-mps-control'],input=cmd+'\n',text=True,timeout=8).strip()
    verify_cuda_mask(gpu)
    rt=ct.CDLL('libcudart.so.12');small=ct.c_void_p()
    if rt.cudaMalloc(ct.byref(small),ct.c_size_t(1<<20)):raise RuntimeError('small CUDA admission failed')
    try:
        servers=query('get_server_list')
        if not servers.isdecimal():raise ValueError('one private server required')
        pid=os.getpid();clients=query('get_client_list '+servers)
        limit=query(f'get_device_pinned_mem_limit {servers} {gpu}')
        server=client_limit(servers,clients,limit,pid)
    finally:
        if rt.cudaFree(small):raise RuntimeError('admission allocation release failed')
    codes=witness()  # large refusal probe only after PID and limit are independently confirmed
    return dict(probe_pid=pid,server=server,gpu=gpu,server_limit=limit,cuda_codes=codes,
                host_limit=int((cg/'memory.max').read_text()),swap=int((cg/'memory.swap.max').read_text()),
                probe_only=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('gib',type=int,choices=(2,4))
    print(json.dumps(verify(p.parse_args().gib),sort_keys=True))
