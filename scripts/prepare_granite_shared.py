"""Prepare the native shared bank from publisher-verified BF16 tensor ranges."""
import argparse
from hashlib import sha256
from pathlib import Path
from audit_granite_control import read, require
from harpq.granite_experts import tensor_bytes
from harpq.granite_progressive import BF16_INDEX
from harpq.granite_shared import bank_chunks, geometry


def run(assets, index, out):
    table = read(index, BF16_INDEX)["tensors"]
    require({k for k,v in table.items() if len(v[3]) == 1} == set(dict(geometry())), "shared geometry")
    def tensors():
        for name, shape in geometry():
            entry = table[name]
            value = tensor_bytes(assets, entry)
            require(tuple(entry[2]) == shape and sha256(value).hexdigest() == entry[3][0], "shared tensor: " + name)
            yield value
    with (out/"shared.bf16").open("xb") as f:
        pins = b"".join(bank_chunks(tensors(), f))
    with (out/"shared.pins").open("xb") as f:
        f.write(pins)
    print("shared bank bytes, pin count, root:", (out/"shared.bf16").stat().st_size, len(pins)//32, sha256(pins).hexdigest())


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("assets","index","out"):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
