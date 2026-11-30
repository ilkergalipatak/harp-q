"""Private byte-for-byte copies; an inode seal is local to one host/filesystem."""
import hashlib,os,shutil,stat
from pathlib import Path
from .integrity import sha256_file


def _safe(name):
    p=Path(name)
    if not p.parts or p.is_absolute() or '..' in p.parts or str(p)!=name:raise ValueError('invalid fixture name')


def _identity(p):
    s=p.lstat()
    if (not stat.S_ISREG(s.st_mode) or stat.S_IMODE(s.st_mode)!=0o400 or s.st_nlink!=1
            or s.st_uid!=os.getuid()):raise ValueError('not an owned single-link sealed file')
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def create_copies(root,expected,sources):
    if not expected or set(expected)!=set(sources):raise ValueError('incomplete source inventory')
    for n in expected:_safe(n)
    if root.resolve()!=root or shutil.disk_usage(root.parent).free < sum(v[0] for v in expected.values())+(64<<20):
        raise ValueError('noncanonical fixture path or insufficient space')
    root.mkdir(mode=0o700);out={}
    for n,(size,h) in sorted(expected.items()):
        src=sources[n];p=root/n;p.parent.mkdir(mode=0o700,exist_ok=True,parents=True)
        if src.is_symlink() or not src.is_file() or src.stat().st_size!=size:raise ValueError('invalid source: '+n)
        digest=hashlib.sha256()
        with src.open('rb') as f,p.open('xb') as w:
            while data:=f.read(2<<20):w.write(data);digest.update(data)
            w.flush();os.fsync(w.fileno());os.fchmod(w.fileno(),0o400)
        if digest.hexdigest()!=h or p.samefile(src):raise ValueError('copy integrity: '+n)
        out[n]=dict(sha=h,id=_identity(p))
    check_copies(root,expected,out)
    return out


def check_copies(root,expected,meta):
    """Authenticate contents before eviction. Inode timestamps alone can collide."""
    paths=check_copy_identities(root,expected,meta)
    for p in paths:
        n=str(p.relative_to(root))
        if sha256_file(p)!=expected[n][1] or _identity(p)!=meta[n]['id']:
            raise ValueError('fixture content changed: '+n)
    return paths


def check_copy_identities(root,expected,meta):
    """Inventory only; safe to repeat after eviction without faulting pages in."""
    if root.resolve()!=root or root.stat().st_uid!=os.getuid() or stat.S_IMODE(root.stat().st_mode)!=0o700:
        raise ValueError('expected canonical private owner-only fixture')
    files=set()
    for p in root.rglob('*'):
        if p.is_symlink():raise ValueError('linked fixture')
        if not p.is_dir():files.add(str(p.relative_to(root)))
    if not files or files!=set(meta) or files!=set(expected):raise ValueError('incorrect fixture inventory')
    paths=[]
    for n in sorted(files):
        _safe(n);p=root/n;identity=_identity(p)
        if meta[n]!={'sha':expected[n][1],'id':identity} or identity[2]!=expected[n][0]:
            raise ValueError('fixture changed after materialization: '+n)
        paths.append(p)
    return paths


def check_cold_pages(expected,meta,data):
    page=data['page_size']
    if type(page)!=int or page<4096 or page&(page-1) or set(meta)!=set(expected):
        raise ValueError('invalid page size or cloned weights')
    seen=set();want={}
    for n,(size,h) in expected.items():
        rec=meta[n];ident=rec['id']
        if (rec['sha']!=h or len(ident)!=5 or any(type(v)!=int or v<0 for v in ident)
            or ident[2]!=size or tuple(ident[:2]) in seen):raise ValueError('bad cloned weight identity')
        seen.add(tuple(ident[:2]));want[n]=[(size+page-1)//page,0]
    count=sum(v[0] for v in want.values())
    if (data['files']!=len(expected) or data['bytes']!=sum(v[0] for v in expected.values())
        or data['after']!=want or data['pages']!=count or not 0<=data['before']<=count):
        raise ValueError('not all private model pages were observed cold')
