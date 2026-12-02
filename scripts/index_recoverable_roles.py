"""Create HQROLE02 metadata/policies beside a sealed HQRPAIR1 bank, sharing its payloads."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.recoverable_pairs import RECORD, read_pair, role_plans
from harpq.recoverable_roles import INDEX, EXTENT, role_record
from read_recoverable_pairs import MANIFEST


def index(bank, out, library):
    if sha256_file(bank/"manifest.json") != MANIFEST:
        raise ValueError("unknown source bank")
    source = json.loads((bank/"manifest.json").read_text())
    idx = (bank/"index.bin").read_bytes()
    if sha256(idx).hexdigest() != source["files"]["index.bin"][1]:
        raise ValueError("source index changed")
    crc = native_checksum(library)
    out.mkdir(mode=0o700)
    with (bank/"base.pack").open("rb") as p, (bank/"res.pack").open("rb") as c, (out/"index.bin").open("xb") as dst:
        for i in range(3584):
            rec = idx[i*RECORD.size:(i+1)*RECORD.size]
            parent, child = read_pair(p.fileno(),c.fileno(),i,rec,crc=crc)
            dst.write(role_record(parent,child[:EXTENT],child[EXTENT:],crc=crc))
    files = {k:source["files"][k] for k in ("base.pack","res.pack","centers.f32")}
    files["index.bin"] = [(out/"index.bin").stat().st_size,sha256_file(out/"index.bin")]
    with (out/"manifest.json").open("x") as f:
        json.dump(dict(format="HQROLE02",record=INDEX.format,geometry=[32,112,2],parent=327680,
                       child=EXTENT,child_sha="SHA256(parent_sha256 || role_u8 || child)",
                       source=source["source"],files=files),f,sort_keys=True)
    policy_dir = out/"policies"
    policy_dir.mkdir(mode=0o700)
    for name,mask in role_plans().items():
        (policy_dir/(name+".bits")).write_bytes(np.packbits(mask,bitorder="little").tobytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("bank","out","crc_library"):
        parser.add_argument(n,type=Path)
    a=parser.parse_args()
    index(a.bank,a.out,a.crc_library)
