"""Record conventional Q4 on two sealed histories in both orders; no true last target is sent."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from audit_mc1_deployment32 import panel_inputs,require
from audit_mc1_quarter import GPU
from harpq.integrity import sha256_file
from harpq.mc1_decode_history import CASES,q4_batches,remaining
from harpq.qconfirm import check_placement
from score_llama_control import GGUF


def payload(row):
    return ' '.join(str(i) for batch in q4_batches(row) for i in batch).encode('ascii')


def collect(work,confirm,exe,gguf,panel=False):
    from harpq import mixtral_wsl as wsl
    data=panel_inputs(confirm);require(sha256_file(gguf)==GGUF)
    records=[]
    with wsl.gpu_lock(GPU):
        wsl.verify_cuda_mask(GPU)
        roster=remaining() if panel else CASES
        for rev in (False,True):
            for name,k,i in (roster[::-1] if rev else roster):
                tag=f'{name if panel else k}-r{int(rev)}';buf=payload(data[k][i]);idle=wsl.check_idle(GPU)
                out,log=(work/(tag+s) for s in ('.f32','.stderr'))
                with out.open('xb') as f,log.open('xb') as err:
                    subprocess.run([exe,gguf,'33','quality-history64'],input=buf,stdout=f,stderr=err,check=True,timeout=180)
                require(out.stat().st_size==64*32000*4);check_placement({},33,log.read_text())
                records.append(dict(tag=tag,input=sha256(buf).hexdigest(),raw=sha256_file(out),stderr=sha256_file(log),idle=idle))
    with (work/'source.json').open('x') as f:
        json.dump(dict(exe=sha256_file(exe),gguf=GGUF,gpu=GPU,runs=records),f,sort_keys=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('work','confirm','exe','gguf'):p.add_argument(k,type=Path)
    p.add_argument('--panel',action='store_true')
    collect(**vars(p.parse_args()))
