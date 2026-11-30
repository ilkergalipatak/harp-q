"""Separate private, authenticated, single-link files for a guest-cache-cold development screen."""
import argparse,json,mmap,os
from pathlib import Path
from anchor_private_weights import resident,q4_inventory
from audit_k_tail import MANIFEST
from budget_scope import cold_private
from harpq.anchor_private import check_copies,check_copy_identities,create_copies,check_cold_pages
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes


def packet_inventory(manifest):
    raw=bound_bytes(manifest,MANIFEST,1<<20)
    m=json.loads(raw);inv={"manifest.json":(len(raw),MANIFEST)}
    inv.update({n:(4096*4,h) for n,h in m["norms"].items()})
    for n,v in m["index"].items():
        for i,t in enumerate(zip(v["size"],v["sha"],strict=True)):inv[f"{n}.{i}"]=t
    if len(inv)!=551:raise ValueError("wrong model file set")
    return inv


def cold_view(root,sha,arm):
    meta=json.loads(bound_bytes(root/"seal.json",sha,1<<20))[arm];where=root/arm
    expected=q4_inventory() if arm=="q4" else packet_inventory(where/"manifest.json")
    files=check_copy_identities(where,expected,meta)
    if not os.statvfs(where).f_flag & os.ST_RDONLY:raise ValueError("fixture not mounted read-only")
    before=sum(resident(p)[1] for p in files)
    check_copies(where,expected,meta)
    pages=cold_private(where,files)
    state={p.name:list(resident(p)) for p in files}
    result=dict(seal=sha,arm=arm,files=len(files),bytes=sum(s for s,_ in expected.values()),
                page_size=mmap.PAGESIZE,pages=pages,before=before,after=state)
    check_cold_pages(expected,meta,result);check_copy_identities(where,expected,meta)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("root","packs","gguf"):p.add_argument(n,type=Path)
    a=p.parse_args();a.root.mkdir(mode=0o700)
    inv=packet_inventory(a.packs/"manifest.json")
    copy=create_copies(a.root/"packet",inv,{n:a.packs/n for n in inv})
    other=create_copies(a.root/"q4",q4_inventory(),{"model.gguf":a.gguf})
    path=a.root/"seal.json"
    with path.open("x") as f:json.dump(dict(packet=copy,q4=other),f,sort_keys=True)
    print(sha256_file(path),flush=True)
