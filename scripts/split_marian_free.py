"""Freeze minimal worker views of the already sealed WMT panel."""
import argparse
from pathlib import Path
from audit_marian_bands import read
from audit_marian_wmt_teacher import PANEL
from harpq.integrity import sha256_file
from harpq.marian_generate import blind_rows
from prepare_marian_bands import save

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = read(a.panel, PANEL)["rows"]
    for mode, view in (("free", blind_rows(rows)),
                       ("teacher", [{k:r[k] for k in ("id","src","tgt")} for r in rows])):
        path = a.out/(mode+".json")
        save(path, dict(panel=PANEL, rows=view))
        print(mode, sha256_file(path))
