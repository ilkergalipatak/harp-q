"""Collect the frozen AB/BA/AB sweep, in isolated sequential fresh processes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('assets','old-library','library','output'):
        p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',HF_HUB_OFFLINE='1',
             CUBLAS_WORKSPACE_CONFIG=':4096:8')
    a.output.mkdir(mode=0o700)
    for i,modes in enumerate([('serial','group'),('group','serial'),('serial','group')]):
        for m in modes:
            subprocess.run([sys.executable,Path(__file__).with_name('run_packet_prefill.py'),
                            '--model','mistral','--mode',m,'--budget','split','--timing',
                            '--library',a.old_library if m=='serial' else a.library,'--assets',a.assets,
                            '--output',a.output/f'time-{i}-{m}'],env=env,check=True)
