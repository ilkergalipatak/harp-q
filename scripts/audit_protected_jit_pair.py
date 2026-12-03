"""Post-run CPU audit: price raw uploads, replay both file traces, and compare older masks."""
import json
import sys
from hashlib import file_digest
from pathlib import Path

import numpy as np
from price_online_lease import PLAN, catalog, checked
from protected_jit import verify_reads
from protected_seek import verify_seek_reads


def load(path, pin):
    with path.open("rb") as f:
        if file_digest(f, "sha256").hexdigest() != pin:
            raise ValueError("receipt identity mismatch")
    return json.loads(path.read_bytes())


def audit(root, old, seek_pin):
    seek = load(root/"control/seek.json", seek_pin)
    oracle = load(root/"oracle.json", seek["native_receipt"])
    split = load(root/"serve.json", oracle["serve"])
    splits = load(root/"reads.json", split["trace"])
    seeks = load(root/"control/seek-reads.json", seek["trace"])
    with old.open("rb") as f:
        if file_digest(f,"sha256").hexdigest() != "f0b5ccc502e2ef02346bb156bbe929224e05aef8e8428690ebe4ccd8f9f20105":
            raise ValueError("different archived cohort")
    archived = np.load(old, mmap_mode="r", allow_pickle=False)
    a, b = catalog("split"), catalog("seekable")
    bundled = np.zeros(448, dtype=bool)
    bundled[checked("../budget.json",PLAN)["dual"]["group_ids"]] = True
    rows = []
    for pos,r,z,s,u in zip((0,511,512,1023),split["records"],seek["records"],splits,seeks,strict=True):
        m = np.array(r["mask"])
        sa = verify_reads(m,s,a[1],a[0],(84,133))
        sb = verify_seek_reads(m,bundled.reshape(32,14),u,b[1],b[0],(84,133))
        # Cached whole endpoints have a different host-to-device representation on even layers.
        d = sum(4718592 if bundled[k] and k//14%2==0 else 3735552 if bundled[k] else
                2621440 + (1114112 if k//14%2==0 or m.flat[k] else 0)
                + (983040 if k//14%2==0 and m.flat[k] else 0) for k in range(448))
        if (r["pos"] != pos or z["pos"] != pos or sa != r["bill"] or sb != z["bill"]
                or z["weight_h2d"] != d or sum(r["weight_h2d"]) != z["split_h2d"]
                or z["split_file"] != sa["total"]):
            raise ValueError("inconsistent measured against independently reconstructed bill")
        rows.append(dict(pos=pos,split_file=sa["total"],split_h2d=z["split_h2d"],
                         seek_file=sb["total"],seek_h2d=d,seek_upgrades=sb["separate_upgrades"],
                         bundled_unselected=sb["bundled_unselected"],
                         different_from_batched=int(np.count_nonzero(archived[pos]!=m))))
    return dict(rows=rows,all_high_split_catalog=a[0]+sum(e[1] for e in a[1].values()),
                split_mandatory=sa["mandatory"],split_index=sa["index"],split_marginal=sa["marginal"],
                seek_mandatory=sb["mandatory"],seek_index=sb["index"],serve=oracle["serve"],
                native=seek["native_receipt"],seek=seek_pin,quality_scored=False)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("catalog checks required")
    print(json.dumps(audit(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]),sort_keys=True))
