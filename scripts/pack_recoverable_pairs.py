"""Emit the private HQRPAIR1 bank on WSL from the pinned GGUF, without downloads."""
import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_packing import native_checksum
from harpq.pair_stripe import planes
from harpq.recoverable_pairs import RECORD, PARENT, CHILD, centers, seal_pair

SOURCE = "5eaf11887f5dfefd423d235610c68177c71a3a629c8248537e2a45ef46b3ed32"
BASE_PIN = "88046fb644f724fef54c2390df3a74df707c5ebd8c218059ce29b48f727e1d29"
RES_PIN = "37930c243a72292bdfe08e72ce5203a58c4e40681d8ff5e1dfe7c995a9640537"


def pack(source, dest, library):
    if sha256_file(source) != SOURCE:
        raise ValueError("wrong Q4_K_M model")
    crc = native_checksum(library)
    tensors = {t.name:t for t in gguf.GGUFReader(str(source)).tensors}
    counts = np.zeros((32,2,16),dtype=np.int64)
    dest.mkdir(mode=0o700)
    with (dest/"base.pack").open("xb") as bp, (dest/"res.pack").open("xb") as cp, (dest/"index.bin").open("xb") as ix:
        for i in range(32):
            for j in range(112):
                paired = []
                for k, role in enumerate(("gate","up")):
                    tensor = tensors[f"blk.{i}.ffn_{role}.weight"]
                    if tensor.tensor_type.name != "Q4_K" or tensor.data.shape != (14336,2304):
                        raise ValueError("wrong tensor layout")
                    raw = tensor.data[128*j:128*(j+1)].reshape(2048,144)
                    histogram = np.bincount(raw[:,16:].ravel(),minlength=256).reshape(16,16)
                    counts[i,k] += histogram.sum(0)+histogram.sum(1)
                    paired.append(planes(raw))
                parent,child = [b"".join(parts) for parts in zip(*paired)]
                ix.write(seal_pair(parent,child,crc=crc))
                bp.write(parent)
                cp.write(child)
    if not np.all(counts.sum(-1) == 14336*4096):
        raise ValueError("incomplete population for centers")
    (dest/"centers.f32").write_bytes(centers(counts).tobytes())
    files = {n:[(dest/n).stat().st_size,sha256_file(dest/n)]
             for n in ("base.pack","res.pack","index.bin","centers.f32")}
    if (files["base.pack"][1],files["res.pack"][1]) != (BASE_PIN,RES_PIN):
        raise ValueError("ordered payload does not reproduce the price preflight")
    with (dest/"manifest.json").open("x") as f:
        json.dump(dict(format="HQRPAIR1",roles=["gate","up"],layers=32,pairs=112,
                       record=RECORD.format,price=[PARENT,CHILD],source=SOURCE,files=files),f,sort_keys=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","dest","crc_library"):
        parser.add_argument(arg,type=Path)
    a = parser.parse_args()
    pack(a.source,a.dest,a.crc_library)
