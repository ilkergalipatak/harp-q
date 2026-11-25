"""Time the three preregistered arm orders after correctness passes. Run one suite per root."""
import argparse
from pathlib import Path
import subprocess
import sys

from audit_base_residency import ORDERS, audit


def run(root, baseline):
    audit(root, baseline, correctness_only=True)
    destinations = [root/f'time-{i}-{a}' for i,order in enumerate(ORDERS) for a in order]
    if any(d.exists() for d in destinations):
        raise FileExistsError('timing destination already exists; preserve the earlier trial')
    for i,order in enumerate(ORDERS):
        for a in order:
            opts = ['--budget','zero' if a=='z' else 'split512']
            if a=='s': opts.append('--selective-base')
            command = [sys.executable, str(Path(__file__).with_name('run_mistral_pilot.py')),
                       '--root',str(baseline), '--library',str(root/'src/build/cuda/native/cuda/libharpq_torch_projection.so'),
                       '--full','--mode','stream','--traffic','--output',str(root/f'time-{i}-{a}'),*opts]
            print(f'round {i+1}, arm {a}',flush=True)
            subprocess.run(command,check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path); p.add_argument('baseline',type=Path)
    a=p.parse_args(); run(a.root.resolve(),a.baseline.resolve())
