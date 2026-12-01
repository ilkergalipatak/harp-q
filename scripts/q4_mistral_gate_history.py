"""Same two development histories in both orders on the sealed conventional engine."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import subprocess
import numpy as np
from audit_mc1_decode_history import EXE,GPU,require
from harpq import mixtral_wsl as wsl
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.physical_cohort import PROMPT_DEV
from harpq.mistral_transfer import model_ids,q4_schedule
from harpq.qconfirm import check_placement
from qgroup_study import write
from score_llama_control import GGUF
from score_mc1_history_q4 import payload


def collect(panel,exe,gguf,out,screen_inputs=None):
    require((sha256_file(exe),sha256_file(gguf))==(EXE,GGUF))
    if screen_inputs:
        rows=model_ids(panel,screen_inputs);order=q4_schedule()
    else:
        rows=np.load(BytesIO(bound_bytes(panel,PROMPT_DEV,65536)),allow_pickle=False)
        require(rows.shape==(64,65) and rows.dtype==np.int64);order=(0,63,63,0)
    seen={};periods=[]
    with wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU)
        for j,i in enumerate(order):
            idle=wsl.check_idle(GPU)
            wire=' '.join(map(str,rows[i])).encode('ascii') if screen_inputs else payload(rows[i])
            raw=out/f'p{j}.f32';log=out/f'p{j}.stderr'
            with raw.open('xb') as f,log.open('xb') as err:
                subprocess.run([exe,gguf,'33','quality-history64'],input=wire,stdout=f,stderr=err,timeout=180,check=True)
            check_placement({},33,log.read_text());pin=sha256_file(raw)
            require(raw.stat().st_size==64*32000*4 and seen.setdefault(i,pin)==pin)
            periods.append(dict(row=i,raw=pin,stderr=sha256_file(log),input=sha256(wire).hexdigest(),idle=idle))
    write(out/'result.json',dict(panel=screen_inputs or PROMPT_DEV,gpu=GPU,exe=EXE,gguf=GGUF,periods=periods))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('panel','exe','gguf','out'):p.add_argument(k,type=Path)
    p.add_argument('--screen-inputs',metavar='SHA256')
    collect(**vars(p.parse_args()))
