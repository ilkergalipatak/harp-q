"""Compile one switchable low and one upgrade for all real Mistral groups."""
from contextlib import ExitStack
from hashlib import sha256, file_digest
import json
import os
from pathlib import Path
import shutil

from physical_gate_index import make_index, parse_index
from price_online_lease import catalog
from unionpkg.two_endpoint_union import members


def build(out):
    old_index, old = catalog("split")
    bank = out / "mask-free"
    bank.mkdir(mode=0o700)
    sizes = {s:sum(old[k,t][1] for k in range(448) for t in members(k)[s]) for s in (0,1)}
    if shutil.disk_usage(bank).free < sum(sizes.values()) + (128<<20):
        raise OSError("insufficient free space")
    entries = []
    with ExitStack() as stack:
        src={s:stack.enter_context(Path(f"split/{s}.pack").open("rb")) for s in (0,1,2)}
        dst={s:stack.enter_context((bank/f"{s}.pack").open("xb")) for s in sizes}
        for s,n in sizes.items():os.posix_fallocate(dst[s].fileno(),0,n)
        for k in range(448):
            for s,stages in enumerate(members(k)):
                blocks=[]
                for t in stages:
                    offset,n,pin=old[k,t]
                    raw=os.pread(src[t].fileno(),n,offset)
                    assert len(raw)==n and sha256(raw).digest()==pin
                    blocks.append(raw)
                raw=b"".join(blocks)
                entries.append((k,s,dst[s].tell(),len(raw),sha256(raw).digest()))
                assert dst[s].write(raw)==len(raw)
        for s,f in dst.items():
            assert f.tell()==sizes[s]
            f.flush();os.fsync(f.fileno())
    ix=make_index(entries);assert len(parse_index(ix,sizes))==896
    with (bank/"index.bin").open("xb") as f:
        f.write(ix);f.flush();os.fsync(f.fileno())
    fd=os.open(bank,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)
    files={}
    for p in sorted(bank.iterdir()):
        with p.open("rb") as f:pin=file_digest(f,"sha256").hexdigest()
        stat=p.stat()
        files[p.name]=[stat.st_size,stat.st_blocks*512,pin]
        assert stat.st_blocks*512>=stat.st_size
    return dict(files=files,logical=sum(v[0] for v in files.values()),
                allocated=sum(v[1] for v in files.values()),index=len(ix),
                index_saved=old_index-len(ix))


if __name__=="__main__":
    if not __debug__:raise RuntimeError("require checks")
    print(json.dumps(build(Path(os.environ["OUT"])),sort_keys=True))
