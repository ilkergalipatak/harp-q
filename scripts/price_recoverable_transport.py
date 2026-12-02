"""Reproduce both WSL weights-only prices without writing any derived weight data."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zlib

import gguf

from harpq.integrity import sha256_file
from harpq.recoverable_transport import aligned_choice, ideal_cache
from read_recoverable_pairs import MANIFEST


def scan(bodies, n):
    total = short = count = 0
    identity = sha256()
    for b in bodies:
        if len(b) != n:
            raise ValueError("truncated input")
        identity.update(b)
        z = zlib.compress(b, 6)
        if zlib.decompress(z) != b:
            raise ValueError("wrong restored bytes")
        extent, compressed = aligned_choice(n, len(z))
        total += extent
        short += compressed
        count += 1
    if count != 3584:
        raise ValueError("incomplete bank")
    return dict(raw_bytes=count*n, aligned_best_bytes=total, compressed_extents=short), identity.hexdigest()


def price(bank, source):
    manifest = bank / "manifest.json"
    if sha256_file(manifest) != MANIFEST:
        raise ValueError("wrong paired bank")
    meta = json.loads(manifest.read_bytes())
    if sha256_file(source) != meta["source"]:
        raise ValueError("wrong static model")
    banks = {}
    for name, n in (("base.pack", 327680), ("res.pack", 262144)):
        with (bank / name).open("rb") as f:
            row, pin = scan(iter(lambda: f.read(n), b""), n)
        if [row["raw_bytes"], pin] != meta["files"][name]:
            raise ValueError("source stream does not match its manifest")
        banks[name] = row
    split = sum(v["aligned_best_bytes"] for v in banks.values())
    cost = split + meta["files"]["index.bin"][0] + meta["files"]["centers.f32"][0] + manifest.stat().st_size
    cap = 1673914919
    cold = dict(banks=banks, optimistic_bill=cost, over_cap=cost-cap, pass_price=cost<=cap,
                zlib=zlib.ZLIB_RUNTIME_VERSION)
    tensors = {t.name:t for t in gguf.GGUFReader(str(source)).tensors}

    def native_pairs():
        for i in range(32):
            ts = [tensors[f"blk.{i}.ffn_{r}.weight"] for r in ("gate","up")]
            if any(t.tensor_type.name != "Q4_K" or t.data.shape != (14336,2304) for t in ts):
                raise ValueError("unexpected Q4 layout")
            for j in range(112):
                yield b"".join(t.data[j*128:(j+1)*128].tobytes() for t in ts)

    static_row, _ = scan(native_pairs(), 589824)
    static = static_row["aligned_best_bytes"]
    rows = [ideal_cache(split, static, n << 20) for n in (256,512)]
    canonical = json.dumps(cold, sort_keys=True).encode("ascii")
    control = dict(source=meta["source"], lossless=sha256(canonical).hexdigest(),
                   split_cold=split, static_cold=static, static_compressed=static_row["compressed_extents"],
                   rows=rows, gate=all(r["saving_pct"] >= 5 for r in rows))
    return cold, control


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("gguf", type=Path)
    a = p.parse_args()
    for record in price(a.bank, a.gguf):
        print(json.dumps(record, sort_keys=True))
