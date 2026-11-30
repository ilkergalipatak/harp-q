"""Freeze a native model-client admission, or materialize only its private Q4. No MPS configuration."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import platform
import time
from harpq.anchor_mps import native_only
from harpq.anchor_private import check_copies,create_copies
from harpq.integrity import sha256_file
from harpq.micro_cold import candidate_files,load_sealed
from harpq.micro_native_pair import profile


def register(a):
    native_only(platform.system(),platform.release())
    from anchor_live_client import snapshot
    from anchor_private_weights import q4_inventory
    from harpq.mixtral_wsl import gpu_lock,full_gpu
    gpu=full_gpu(os.environ['CUDA_VISIBLE_DEVICES'])
    with gpu_lock(gpu):
        hpin=sha256_file(a.harp/'seal.json');qpin=sha256_file(a.q4/'seal.json')
        check_copies(a.harp/'model',candidate_files(a.harp),load_sealed(a.harp/'seal.json',hpin))
        check_copies(a.q4/'q4',q4_inventory(),load_sealed(a.q4/'seal.json',qpin)['q4'])
        lib=sha256_file(a.bin/'libclient.so');exe=sha256_file(a.bin/'wire-control')
        pre=snapshot(gpu)
        p=profile(platform.system(),platform.release(),pre,time.monotonic_ns(),lib,exe,hpin,qpin)
        with a.out.open('x') as f:json.dump(p,f,sort_keys=True)
        print(sha256_file(a.out))


if __name__=='__main__':
    p=ArgumentParser(description=__doc__);subs=p.add_subparsers(dest='action',required=True)
    reg=subs.add_parser('register')
    for k in ('harp','q4','bin','out'):reg.add_argument(k,type=Path)
    cp=subs.add_parser('private-q4');cp.add_argument('gguf',type=Path);cp.add_argument('out',type=Path)
    a=p.parse_args()
    if a.action=='register':register(a)
    else:
        from anchor_private_weights import q4_inventory
        if a.out!=a.out.resolve():raise ValueError('canonical new private directory required')
        a.out.mkdir(mode=0o700)
        meta=create_copies(a.out/'q4',q4_inventory(),{'model.gguf':a.gguf})
        with (a.out/'seal.json').open('x') as f:json.dump({'q4':meta},f,sort_keys=True)
        print(sha256_file(a.out/'seal.json'))
