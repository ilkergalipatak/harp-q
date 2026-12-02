"""Inside the matched host scope. No panel, targets, other arms, or network."""
import argparse
from pathlib import Path
import subprocess
from budget_scope import cgroup,cold_private,save
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.v4_history import HISTORIES
from array import array
import sys

GPU='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
IDS=HISTORIES[0][1]  # Original 22-position control, used by archived audits.


def run(a):
    cg=cgroup(a.gib);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    length,ids_pin=HISTORIES[a.history_row]
    if a.ids.stat().st_size!=8*length or sha256_file(a.ids)!=ids_pin or sys.byteorder!='little':raise ValueError('wrong replay inputs')
    ids=array('q');ids.frombytes(a.ids.read_bytes())
    wire=' '.join(map(str,ids)).encode()
    pages=cold_private(a.gguf.parent,[a.gguf])
    if pages!=1066514:raise ValueError('unexpected number of evicted GGUF pages')
    raw=a.out/'scores.f32';log=a.out/'control.log'
    with raw.open('xb') as f,log.open('xb') as err:
        subprocess.run([a.exe,a.gguf],input=wire,stdout=f,stderr=err,check=True,timeout=600)
    save(a.out/'result.json',dict(scope=cg.name,gib=a.gib,idle=idle,pages=pages,gpu=GPU,
        ids=ids_pin,exe=sha256_file(a.exe),scores=sha256_file(raw),log=sha256_file(log),
        host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('exe','gguf','ids','out'):p.add_argument(k,type=Path)
    p.add_argument('--history-row',type=int,choices=HISTORIES,default=0)
    p.add_argument('gib',type=int,choices=(2,4));a=p.parse_args()
    with wsl.gpu_lock(GPU):run(a)
