"""Linux-only offline counter-check: replay selected frames, separate from GPU clocks."""
import argparse
import json
from pathlib import Path
from audit_marian_bands import ARMS, SEAL, read, require
from budget_scope import read_bytes
from harpq.marian_bands import StageBands


def replay(root, audit_pin):
    study = read(root/"audit.json", audit_pin)
    seal = read(root/"core/seal.json", SEAL)
    cells = {}
    for arm in ("dynamic", "static", "full", "missing"):
        r = read(root/(arm+"-run")/"result.json", study["pins"][ARMS.index(arm)])
        folder = "base-only" if arm=="missing" else "pack"
        readers = [StageBands(root/folder, i, seal["frames"][i]) for i in range(6)]
        guest = payload = file_bytes = 0
        for token in range(len(r["ids"])):
            for i, reader in enumerate(readers):
                _, band, expected = r["rows"][i][token]
                actual = []
                for b in (range(8) if arm=="full" else [band]):
                    before = read_bytes()
                    data, extents = reader.fetch(b)
                    delta = read_bytes()-before
                    require(delta >= 0, "invalid kernel counter")
                    guest += delta
                    if data is not None:
                        payload += len(data)
                        actual.extend([off, n, len(data)] for off,n in extents)
                        file_bytes += sum(n for off,n in extents)
                require(actual == expected, "extent replay divergence")
        require(guest == file_bytes, f"{arm}: guest block-layer read bytes differ: {guest} != {file_bytes}")
        cells[arm] = dict(guest_bytes=guest, file_bytes=file_bytes, payload=payload, tokens=len(r["ids"]))
    return dict(study=audit_pin, cells=cells)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("root",type=Path);p.add_argument("study_pin")
    a=p.parse_args();print(json.dumps(replay(a.root, a.study_pin),sort_keys=True))
