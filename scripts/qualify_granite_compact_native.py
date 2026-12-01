"""Run the compact decoder with no injected history, only after checking the previous raw cohorts."""
import argparse
import json
from pathlib import Path
import subprocess
from admit_granite_gate8_clock import replay
from audit_granite_compact_pair import INDEX
from audit_marian_bands import GPU,require
from harpq.integrity import sha256_file
from harpq.mixtral_wsl import check_idle,gpu_lock,verify_cuda_mask
from prepare_granite_flat_control import PINS

PANELS=('regression','confirmation')
CAT='e3dfb953698fa4e9d248fc7c14ffb6e526995ebba515174b5e32a52e8558a63b'
CONTROL='PASS HQGC0001 four prefixes, held-parent tail range, rejection and fallback\n'
PRIOR=('full64-gate8-repair-v1','full64-gate8-confirm-v1')


def qualify(r,ctx,d):
    require((d/'control.log').read_text()==CONTROL and sha256_file(d/'compact.idx')==CAT
            and sha256_file(d.parent/'index.json')==INDEX,'input not qualified')
    pins={}
    for i,panel in enumerate(PANELS):
        old=ctx/PRIOR[i];report,common=replay(old,PINS[i],bool(i));require(report['exact'],'prior reference failed')
        directory=d/panel;directory.mkdir();(directory/'input').mkdir()
        ids=directory/'input/prompts.txt'
        with ids.open('xb') as out:out.write((old/'input/prompts.txt').read_bytes())
        require(sha256_file(ids)==common['input/prompts.txt'],'prompt transfer changed')
    for b in ('tight','wide'):
        exe=d/b/'build/native/cuda/harpq_granite_full';pins[b]=sha256_file(exe)
    with gpu_lock(GPU):
        for panel in PANELS:
            for b in ('tight','wide'):
                base=d/panel/b;base.mkdir()
                idle=check_idle(GPU);verify_cuda_mask(GPU)
                with (base/'idle.json').open('x') as file:
                    json.dump(dict(gpu=idle,boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()),file,sort_keys=True)
                subprocess.run(['bash',d/'src/scripts/run_granite_compact_native.sh',r,ctx,d,panel,b,pins[b]],check=True)
                print(panel,b,'finished',flush=True)
    files=['compact.idx','control.log',*(b+'/build/native/cuda/harpq_granite_full' for b in pins),
           *(p+'/input/prompts.txt' for p in PANELS),*(f'{p}/{b}/{n}' for p in PANELS for b in pins
           for n in ('idle.json','q-serial/period.json'))]
    with (d/'workers.sha256').open('x') as f:
        for name in files:print(sha256_file(d/name),name,sep='  ',file=f)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('r','ctx','d'):p.add_argument(name,type=Path)
    qualify(**vars(p.parse_args()))
