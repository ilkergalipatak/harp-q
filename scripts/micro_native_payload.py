"""Portable inventory; optionally create a new private HARP fixture. No network."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import stat
from audit_qcompact import FIT,MANIFEST,MAP,PKG
from harpq.anchor_shared import SHARED,shared_shapes
from harpq.lazy_experts import bound_bytes
from harpq.mistral_spec import names
from harpq.qlang import depth
from harpq.qresident import INDEX,ROWS
from score_llama_control import GGUF


def verify_files(files):
    total=0
    for name,(size,digest,path) in files.items():
        try:fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
        except OSError as e:raise ValueError(f"unavailable regular payload: {name}") from e
        with os.fdopen(fd,"rb") as f:
            info=os.fstat(f.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size!=size:raise ValueError("wrong size/type: "+name)
            h=sha256()
            for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
            if h.hexdigest()!=digest:raise ValueError("wrong SHA-256: "+name)
        total+=size
    return total


def inventory(packs,grouped,shared,fit,maps,rows,gguf):
    files={}
    def meta(name,path,pin,limit):
        raw=bound_bytes(path,pin,limit);files[name]=(len(raw),pin,path);return raw
    idx=json.loads(meta("packs/manifest.json",packs/"manifest.json",MANIFEST,1<<20))["matrices"]
    pkg=json.loads(meta("grouped/result.json",grouped/"result.json",PKG,1<<20))
    tensors=json.loads(meta("shared/shared.json",shared/"shared.json",SHARED,65536))["tensors"]
    meta("routing/fit.json",fit,FIT,1<<20);meta("routing/maps.npz",maps,MAP,2<<20)
    group=pkg["matrices"]
    if (set(idx)!=names(True)[0] or set(group)!={n for n in idx if n.endswith(".up_proj")} or
            pkg["manifest"]!=MANIFEST or pkg["map"]!=MAP or set(shared_shapes())!=set(tensors)):
        raise ValueError("not the frozen portable model")
    for n,original in idx.items():
        if n in group:
            m=group[n];root=grouped;folder="grouped/";levels=2
            files[folder+n+".pages"]=(m["shape"][0]//4*4096,m["pages"],root/(n+".pages"))
            files[folder+n+".table"]=(m["table_bytes"],m["catalog"],root/(n+".table"))
        else:
            m=original;root=packs;folder="packs/"
            levels=4 if n.endswith(".down_proj") and int(n.split(".")[2]) in (1,24,29,30) else depth(n,"full")
        for s in range(levels):
            leaf=n+"."+str(s);files[folder+leaf]=(m["size"][s],m["sha"][s],root/leaf)
    for name,shape in shared_shapes().items():files["shared/"+name]=(2*math.prod(shape),tensors[name],shared/name)
    files["routing/rows.sha"]=(ROWS*32,INDEX,rows)
    files["external/model.gguf"]=(4368439488,GGUF,gguf)
    return files

if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    for k in ("packs","grouped","shared","fit","maps","rows","gguf"):p.add_argument(k,type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--verify",action="store_true",help="read every byte; do not run during clocks")
    mode.add_argument("--private-harp",type=Path,help="new canonical directory, copy just the current HARP candidate")
    a=p.parse_args();files=inventory(a.packs,a.grouped,a.shared,a.fit,a.maps,a.rows,a.gguf)
    if a.verify:verify_files(files)
    report=json.dumps({n:[length,digest] for n,(length,digest,_) in files.items()},sort_keys=True)
    if a.private_harp is None:print(report)
    else:
        from harpq.anchor_private import create_copies
        from harpq.micro_cold import PAYLOAD, candidate_files
        from harpq.integrity import sha256_file
        root=a.private_harp
        if root!=root.resolve() or sha256((report+'\n').encode()).hexdigest()!=PAYLOAD:
            raise ValueError('noncanonical destination or different candidate')
        root.mkdir(mode=0o700)
        with (root/'files.json').open('x') as f:print(report,file=f)
        expected=candidate_files(root)
        meta=create_copies(root/'model',expected,{n:files[n][2] for n in expected})
        with (root/'seal.json').open('x') as f:json.dump(meta,f,sort_keys=True)
        print(sha256_file(root/'seal.json'),flush=True)
