"""WSL-only optimistic I/O path: the physical warm parent set, no model/GPU work."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import mmap
import os
from pathlib import Path
from time import monotonic_ns

from audit_rank_budget import read, MANIFEST
from audit_ram_parent_split import EXTERNAL
from budget_scope import cgroup,read_bytes,save
from harpq.down_generation import PACK, DOWNS
from harpq.mistral_cell_pack import wire_name
from harpq.ram_parents import disk_stages
from audit_qcompact import PKG

CHUNK=2<<20


def run(a):
    cg=cgroup(a.gib); old=read(a.ext/'result.json',EXTERNAL)
    f=a.ext/f'r0-{a.gib}H'/'dev-learned'
    ref=read(f/'result.json',old['cells'][f'r0-{a.gib}H']['receipt'],16<<20)
    idx=read(a.original/'manifest.json',MANIFEST)['matrices']
    mc=read(a.mc/'manifest.json',PACK)['matrices'];up=read(a.group/'result.json',PKG,1<<20)['matrices']
    files=disk_stages(ref['steps'][1],idx)
    if any(disk_stages(st,idx)!=files for st in ref['steps'][2:]):raise ValueError('unexpected moving disk set')
    specs=[]
    for n,j,sz in files:
        if n in DOWNS:meta,root,name=mc[n],a.mc,wire_name(n)
        elif n.endswith('.up_proj'):meta,root,name=up[n],a.group,n
        else:meta,root,name=idx[n],a.original,n
        specs.append((n,j,sz,root/f'{name}.{j}',meta['sha'][j]))
    measure(a,cg,specs)


def measure(a,cg,specs,plans=None):
    """Authenticate every opened file, then time only aligned reads and completion."""
    with ExitStack() as stack:
        jobs=[]; identity=[]
        fds={}
        for n,j,sz,p,pin,*extent in specs:
            off,total=extent or (0,sz)
            if min(off,total-off-sz)<0 or sz<=0 or any(k%4096 for k in (off,sz,total)):
                raise ValueError('invalid sweep extent')
            if p not in fds:
                fds[p]=os.open(p,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
                stack.callback(os.close,fds[p])
            fd=fds[p]
            with p.open('rb') as b:
                st=os.fstat(b.fileno());direct=os.fstat(fd)
                digest=(hashlib.sha256(os.pread(b.fileno(),sz,off)) if extent else hashlib.file_digest(b,'sha256'))
                if (st.st_size!=total or (st.st_dev,st.st_ino)!=(direct.st_dev,direct.st_ino) or digest.hexdigest()!=pin):
                    raise ValueError('physical stage identity mismatch')
            jobs.append((fd,off,sz)); identity.append([n,j,sz,pin])
        bufs=[]
        for lane in range(a.lanes):
            mm=stack.enter_context(mmap.mmap(-1,CHUNK)); buf=memoryview(mm)
            stack.callback(buf.release); buf[::4096]=bytes(CHUNK//4096);bufs.append(buf)
        pool=stack.enter_context(ThreadPoolExecutor(max_workers=a.lanes))
        def lane_read(lane):
            count=total=0
            for fd,offset,size in active[lane::a.lanes]:
                for off in range(0,size,CHUNK):
                    n=min(CHUNK,size-off)
                    if os.preadv(fd,[bufs[lane][:n]],offset+off)!=n:raise OSError('short direct stage read')
                    total+=n;count+=1
            return count,total
        sweeps=[]
        for indices in ([None]*6 if plans is None else plans):
            active=jobs if indices is None else [jobs[i] for i in indices]
            io=read_bytes(); start=monotonic_ns()
            rows=list(pool.map(lane_read,range(a.lanes))); end=monotonic_ns()
            calls,total=map(sum,zip(*rows,strict=True))
            if total!=sum(sz for _,_,sz in active):raise RuntimeError('incomplete sweep')
            sweeps.append(dict(ns=end-start,guest=read_bytes()-io,bytes=total,calls=calls))
    events=dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    peak=int((cg/'memory.peak').read_text())
    if any(events[k]!='0' for k in ('oom','oom_kill')) or not 0<peak<=a.gib<<30:raise RuntimeError('scope failed')
    save(a.out,dict(scope=cg.name,host_gib=a.gib,peak=peak,swap=0,events=events,lanes=a.lanes,
                    chunk=CHUNK,files=identity,sweeps=sweeps,**({'plans':plans} if plans is not None else {})))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('ext','original','mc','group','out'):p.add_argument(k,type=Path)
    p.add_argument('gib',type=int,choices=(2,4));p.add_argument('lanes',type=int,choices=(1,8))
    run(p.parse_args())
