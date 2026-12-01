"""Preflight in a separate GPU process; leave no operator workspace in timed processes."""
import argparse
import json
from pathlib import Path

from harpq.marian_unpack import verify_device
from harpq.mixtral_wsl import check_idle,verify_cuda_mask
from run_marian_bands import GPU,unpack_delta


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('library',type=Path)
    a=p.parse_args();check_idle(GPU);verify_cuda_mask(GPU)
    print(json.dumps(verify_device(a.library,unpack_delta),sort_keys=True,allow_nan=False))
