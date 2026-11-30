"""Generate small static placement metadata only from the sealed B calibration trace."""
import argparse
from pathlib import Path
import numpy as np
from audit_granite_control import read,require
from audit_granite_selected import data
from harpq.granite_rtn_placement import ordering
from harpq.integrity import sha256_file
from prepare_marian_bands import save

TRAIN="c6a2f41f0437a2eded4b987a1ff54c7362f0f1997c4c2579435a84a108353d57"


def freeze(folder):
    r=read(folder/"result.json",TRAIN)
    with data(folder/"witness.npz",r["witness"]) as f:ids=f["ordered"]
    require(ids.shape==(4096,24,8),"training trace")
    rng=np.random.default_rng(620417)
    return dict(train=TRAIN,frequency=ordering(ids.reshape(64,64,24,8)).tolist(),
                seeded=[rng.permutation(32).tolist() for _ in range(24)])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("out",type=Path);a=p.parse_args()
    save(a.out,freeze(a.folder));print(sha256_file(a.out))
