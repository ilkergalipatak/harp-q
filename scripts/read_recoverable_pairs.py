"""Authenticated host-side packet reader. Run in a private, fresh socket directory."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import socket

from harpq.mistral_packing import native_checksum
from harpq.recoverable_pairs import RECORD, checked_plan, read_pair
from harpq.recoverable_roles import INDEX, verified_parent, read_child

MANIFEST = "142c258be1685566ad3aec91564512a775f212a294cfee865819b2d749e7eb3c"


def serve(bank, arm, lib, role_index=None):
    separate = role_index is not None
    directory = role_index or bank
    if separate != (arm in ("rolefull","up","gate","checker","paired")):
        raise ValueError("wrong format for arm")
    manifest = "412719495d102786194975e5a0219669baf0a89d204d0da0f1e75466456c9aed" if separate else MANIFEST
    size = INDEX.size if separate else RECORD.size
    raw = (directory/"manifest.json").read_bytes()
    idx = (directory/"index.bin").read_bytes()
    if (sha256(raw).hexdigest() != manifest or len(idx) != 3584*size or
            json.loads(raw)["files"]["index.bin"][1] != sha256(idx).hexdigest()):
        raise ValueError("untrusted manifest/index")
    if separate:
        plan = bytes([255])*896 if arm=="rolefull" else checked_plan(arm,(directory/"policies"/(arm+".bits")).read_bytes())
        if len(plan)!=896 or int.from_bytes(plan,"little").bit_count() != (7168 if arm=="rolefull" else 3807):
            raise ValueError("wrong role policy")
    child_path = bank/"res.pack"
    if child_path.exists() != (arm != "base"):
        raise ValueError("wrong mount isolation for the child")
    crc = native_checksum(lib)
    rows = []
    with ExitStack() as resources:
        parent = resources.enter_context((bank/"base.pack").open("rb",buffering=0))
        child = resources.enter_context(child_path.open("rb",buffering=0)) if child_path.exists() else None
        sock = resources.enter_context(socket.socket(socket.AF_UNIX))
        sock.settimeout(1200)
        sock.bind("weights.sock")
        sock.listen(1)
        conn = resources.enter_context(sock.accept()[0])
        conn.settimeout(300)
        stream = resources.enter_context(conn.makefile("rb"))
        for i in range(32):
            msg = stream.read(29 if separate else 15)
            wanted = int.from_bytes(msg[1:],"little")
            quota = 112 if arm == "full" else 0 if arm == "base" else 59+i%2
            if separate:
                valid = msg == bytes([i])+plan[28*i:28*i+28]
            else:
                valid = len(msg)==15 and msg[0]==i and wanted.bit_count()==quota
            if not valid:
                raise ValueError("wrong layer request or budget")
            parents, children, paid = [], [], []
            for j in range(112):
                seq = 112*i+j
                at = seq*size
                record = idx[at:at+size]
                if separate:
                    p = parent.read(327680)
                    h = verified_parent(record,p,crc=crc)
                    parents.append(p)
                    for role in range(2):
                        if wanted & (1 << (2*j+role)):
                            children.append(read_child(child.fileno(),seq,role,record,h,crc=crc))
                            paid.append(2*j+role)
                    continue
                buy = bool(wanted & (1 << j))
                p,c = read_pair(parent.fileno(),child.fileno() if buy else None,seq,
                                record,crc=crc)
                parents.append(p)
                if c is not None:
                    children.append(c)
                    paid.append(j)
            conn.sendall(b"".join(parents))
            conn.sendall(b"".join(children))
            rows.append([i,sum(map(len,parents)),paid,sum(map(len,children))])
    with Path("reads.json").open("x") as f:
        json.dump(rows if separate else dict(arm=arm,child_mounted=child is not None,rows=rows),f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank",type=Path)
    parser.add_argument("arm",choices=("full","base","fitted","stride","shift","mid","rolefull","up","gate","checker","paired"))
    parser.add_argument("crc_library",type=Path)
    parser.add_argument("--role-index",type=Path)
    a = parser.parse_args()
    serve(a.bank,a.arm,a.crc_library,a.role_index)
