"""Import-only on WSL: read page presence of the user's existing runtime libraries."""
import base64
import ctypes as C
import importlib._bootstrap as bootstrap
import json
import mmap
import os
from pathlib import Path
import sysconfig
from unittest.mock import patch
import zlib


def run():
    libc=C.CDLL('libc.so.6',use_errno=True)
    libc.mmap.argtypes=[C.c_void_p,C.c_size_t,C.c_int,C.c_int,C.c_int,C.c_long]
    libc.mmap.restype=C.c_void_p
    libc.mincore.argtypes=[C.c_void_p,C.c_size_t,C.c_void_p]
    libc.munmap.argtypes=[C.c_void_p,C.c_size_t]
    assert os.sysconf('SC_PAGE_SIZE')==4096
    root=Path(sysconfig.get_paths()['purelib'])
    cg=Path('/sys/fs/cgroup')/next(l[3:] for l in Path('/proc/self/cgroup').read_text().splitlines()
                                   if l.startswith('0::')).lstrip('/')
    def identity(s):return (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_uid)
    catalog={}
    for sub in ('torch/lib','triton/_C','nvidia'):
        for p in sorted((root/sub).rglob('*.so*')):
            if p.is_symlink() or not p.is_file():continue
            ident=identity(p.stat())
            if ident[2]<1<<20:continue
            assert ident[-1]==os.getuid()
            catalog[str(p.relative_to(root))]=ident
    assert len(catalog)==len(set(catalog.values()))==31 and sum(v[2] for v in catalog.values())<8<<30
    def bitmap(path,key):
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
        try:
            assert identity(os.fstat(fd))==key
            n=key[2]
            ptr=libc.mmap(None,n,mmap.PROT_READ,mmap.MAP_PRIVATE,fd,0)
            if ptr==C.c_void_p(-1).value:raise OSError(C.get_errno(),'read-only file mapping')
            try:
                buf=(C.c_ubyte*((n+4095)//4096))()
                if libc.mincore(ptr,n,buf):raise OSError(C.get_errno(),'mincore failed')
                # No data read, write, madvise, page discard or prefetch.
                return bytes(buf).translate(bytes(x&1 for x in range(256)))
            finally:
                if libc.munmap(ptr,n):raise OSError(C.get_errno(),'munmap failed')
        finally:os.close(fd)
    def io():return int(dict(l.split() for l in Path('/proc/self/io').read_text().splitlines())['read_bytes:'])
    rows=[]
    def snapshot(label):
        current=int((cg/'memory.current').read_text())
        mem=dict(line.split() for line in (cg/'memory.stat').read_text().splitlines())
        before=io()
        maps={k:base64.b64encode(zlib.compress(bitmap(root/k,key),1)).decode('ascii') for k,key in catalog.items()}
        rows.append(dict(label=label,current=current,file=int(mem['file']),shmem=int(mem['shmem']),
                         anon=int(mem['anon']),before=before,after=io(),maps=maps))
    snapshot('entry')
    original=bootstrap._find_and_load;seen=set()
    def load(name,imp):
        value=original(name,imp)
        if name in ('torch','transformers','triton') and name not in seen and not getattr(value.__spec__,'_initializing',False):
            seen.add(name);snapshot(name)
        return value
    with patch.object(bootstrap,'_find_and_load',load):
        import measure_elastic_host  # unchanged transitive imports only; never call run()
    snapshot('imports')
    assert len(seen)==3 and not measure_elastic_host.graph.t.cuda.is_initialized()
    with open('bitmaps.json','x') as f:
        json.dump(dict(catalog=catalog,scope=cg.name,rows=rows),f,sort_keys=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run()
