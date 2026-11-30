"""Post-hoc diagnostic, original checkpoint only; not an offload performance trial."""
import argparse
import json
from pathlib import Path
import numpy as np
from harpq.k_requests import PANEL, select_bulk_rows
from harpq.integrity import sha256_file
from audit_k_tail import npfile
from replay_mistral_original_wsl import original_scores,GPU,wsl

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("model","panel","out"):p.add_argument(k,type=Path)
    a=p.parse_args()
    ids=npfile(a.panel,PANEL)
    a.out.mkdir(mode=0o700)
    with wsl.gpu_lock(GPU):
        values,meta=original_scores(a.model,ids[:,:23])
    scores=select_bulk_rows(values)
    path=a.out/"scores.npy"
    with path.open("xb") as f:np.save(f,scores,allow_pickle=False)
    with (a.out/"run.json").open("x") as f:
        json.dump(dict(**meta,panel=PANEL,scores=sha256_file(path),inputs=ids[:,:23].tolist()),
                  f,sort_keys=True,allow_nan=False)
