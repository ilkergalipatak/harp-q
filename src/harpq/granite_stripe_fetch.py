"""Single-expert HQRG3201 fixture. Receipts bind ranges to the sealed source, not just to themselves."""
from hashlib import sha256
import mmap
import os
import stat

from .granite_rtn_wire import frame_size, unframe

PARTS = (("l00_e00_input", 1024), ("l00_e00_output", 512))


def open_index(path, digest):
    with path.open("rb") as f:
        data = f.read(2049)
    if len(data) != 2048 or sha256(data).hexdigest() != digest:
        raise ValueError("untrusted expert stripe index")
    return data


def read_stage(path, side, stage, rows, pins, *, direct=True):
    if (side not in (0, 1) or stage not in range(4) or len(pins) != 2048
            or any(type(r) != int or r not in range(8) for r in rows)
            or list(rows) != sorted(set(rows))):
        raise ValueError("invalid expert stripe request")
    name, cols = PARTS[side]
    if path.name != f"{name}.{stage}":
        raise ValueError("wrong matrix or stage")
    if not rows:
        return {}, []
    size = frame_size(cols, stage)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECT if direct else 0))
    except FileNotFoundError:
        if stage == 3:
            return {}, []
        raise
    found, receipts = {}, []
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_size % size or info.st_size > 8*size
                or (stage < 3 and info.st_size != 8*size)):
            raise ValueError("partial frame or missing base")
        with mmap.mmap(-1, size) as buf:
            for r in rows:
                off = r*size
                if off >= info.st_size:
                    continue
                if direct:
                    n = os.preadv(fd, [buf], off)
                    raw = buf[:n]
                else:
                    raw = os.pread(fd, size, off)
                idx = ((side*8+r)*4+stage)*32
                if len(raw) != size or sha256(raw).digest() != pins[idx:idx+32]:
                    raise ValueError("short or unauthenticated stripe")
                parent = pins[idx-32:idx] if stage else bytes(32)
                found[r] = unframe(raw, name, 128*r, cols, stage, parent)
                receipts.append((off, size))
    finally:
        os.close(fd)
    return found, receipts


def fetch_suffix(path, side, rows, pins, *, direct=True):
    return read_stage(path, side, 3, rows, pins, direct=direct)
