"""Untimed matched external control. No 65th input or other arm is visible."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import numpy as np
from audit_ffn_floor import GPU
from budget_scope import cgroup,save
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.learned_bands import GATE_INPUT
from harpq.qconfirm import check_placement
from score_llama_control import GGUF

TOOL='08d383e8edaf62ea6bdf18788f53301120a23b435e87443b74f632991df73fc3'


def run(a,input_pin=GATE_INPUT):
    cg=cgroup(4);idle=wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    pins=[line.split() for line in bound_bytes(a.tool,TOOL,4096).decode().splitlines()]
    if len(pins)!=6 or Path(pins[0][1])!=a.exe or any(sha256_file(Path(p))!=h for h,p in pins) or sha256_file(a.gguf)!=GGUF:
        raise ValueError('wrong external toolchain or weights')
    ids=np.frombuffer(bound_bytes(a.inputs,input_pin,32768),'<i8').reshape(64,64)
    known=[];last=[];top=[];lz=[];parts=[]
    for j in (0,32):
        raw=a.out/f'part{j}.f32';log=a.out/f'part{j}.stderr'
        wire=' '.join(map(str,ids[j:j+32].ravel())).encode('ascii')
        with raw.open('xb') as f,log.open('xb') as err:
            subprocess.run([a.exe,a.gguf,'33','quality64'],input=wire,stdout=f,stderr=err,timeout=240,check=True)
        check_placement({},33,log.read_text())
        if raw.stat().st_size!=32*64*32000*4:raise ValueError('short Q4 panel')
        v=np.memmap(raw,dtype='<f4',mode='r',shape=(32,64,32000))
        for k,y in enumerate(v):
            mx=y.max(-1).astype('f8');lz.append(mx+np.log(np.exp(y.astype('f8')-mx[:,None]).sum(-1)))
            top.append(y.argmax(-1).astype('<u2'));last.append(y[-1].copy());known.append(y[np.arange(63),ids[j+k,1:]])
        parts.append([sha256(wire).hexdigest(),sha256_file(raw),sha256_file(log)])
    f=a.out/'q4.npz'
    with f.open('xb') as z:np.savez_compressed(z,known=known,last=last,top=top,lz=lz)
    save(a.out/'result.json',dict(tool=TOOL,gguf=GGUF,inputs=input_pin,output=sha256_file(f),parts=parts,gpu=GPU,idle=idle,
        scope=cg.name,host_peak=int((cg/'memory.peak').read_text()),events=(cg/'memory.events').read_text()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('inputs','tool','exe','gguf','out'):p.add_argument(n,type=Path)
    flags=p.add_mutually_exclusive_group()
    for flag in ('conditional-replica','split-c','sub-d','regret-a'):flags.add_argument('--'+flag,action='store_true')
    a=p.parse_args()
    from harpq.conditional_up import REPL_INPUT,CAL_INPUT
    from harpq.split_purchase import INPUT_C
    from harpq.subband32 import INPUT_D
    with wsl.gpu_lock(GPU):run(a,CAL_INPUT if a.regret_a else INPUT_D if a.sub_d else INPUT_C if a.split_c else REPL_INPUT if a.conditional_replica else GATE_INPUT)
