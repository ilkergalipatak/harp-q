"""Per-file eviction and post-eviction census, shared by Q4 and HARP (Linux, stdlib)."""
import ctypes as ct
import mmap
import os
from budget_scope import cold_private
from harpq.anchor_private import check_copies,check_copy_identities


def resident(p):
    size=p.stat().st_size;count=(size+mmap.PAGESIZE-1)//mmap.PAGESIZE
    with p.open('rb') as f,mmap.mmap(f.fileno(),size,access=mmap.ACCESS_COPY) as mapping:
        addr=ct.addressof(ct.c_char.from_buffer(mapping));vec=(ct.c_ubyte*count)()
        if ct.CDLL(None,use_errno=True).mincore(ct.c_void_p(addr),ct.c_size_t(size),vec):raise OSError(ct.get_errno(),'mincore')
        return count,sum(v&1 for v in vec)


def cold_inventory(where,expected,meta,arm,seal_sha):
    files=check_copy_identities(where,expected,meta)
    if not os.statvfs(where).f_flag & os.ST_RDONLY:raise ValueError('fixture must be mounted read-only in worker namespace')
    before=sum(resident(p)[1] for p in files)
    check_copies(where,expected,meta)
    pages=cold_private(where,files)
    # Separate sweep after every eviction: verification reads no model bytes.
    state={str(p.relative_to(where)):list(resident(p)) for p in files}
    if any(n!=0 for _,n in state.values()) or sum(n for n,_ in state.values())!=pages:raise ValueError('not cold')
    check_copy_identities(where,expected,meta)
    return dict(seal=seal_sha,arm=arm,files=len(files),bytes=sum(x[0] for x in expected.values()),
                page_size=mmap.PAGESIZE,pages=pages,before=before,after=state)
