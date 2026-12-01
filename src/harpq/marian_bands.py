"""Experimental transposed Marian fc2 stripes in the existing HQRA format."""
from contextlib import ExitStack
from hashlib import sha256
import mmap
import os
import stat

import numpy as np

from .anchor_packets import decode_stripe, encode_stripe, frame, frame_size, unframe
from .integrity import crc32c


def strongest(x):
    a = np.asarray(x)
    if a.shape != (2048,) or not np.isfinite(a).all():
        raise ValueError("expected one finite Swish activation")
    return int(np.square(a.astype("f8").reshape(8, 256)).sum(1).argmax())


def dense_levels(weight):
    """Independent algebraic oracle, without consulting packed digits or decoder."""
    wt = np.asarray(weight, dtype="f4")
    if wt.shape != (512, 2048) or not np.isfinite(wt).all():
        raise ValueError("unexpected fc2 weight")
    groups = np.ascontiguousarray(wt.T).reshape(-1, 128)
    s = (abs(groups).max(1, keepdims=True)/7).astype("f2").astype("f4")
    mag = abs(groups)/np.where(s > 0, s, 1)
    q = np.rint(mag).clip(0, 7)
    levels = [4*np.floor(q/4)+1, q]
    for step in (4, 16):
        prev = levels[-1]
        levels.append(prev + np.rint((mag-prev)*step).clip(-2, 1)/step)
    signed_scale = np.copysign(s, groups)
    return tuple((signed_scale*v).reshape(2048, 512).T for v in levels)


def pack_fc2(root, layer, weight, checksum=crc32c):
    if layer not in range(6) or weight.shape != (512, 2048):
        raise ValueError("unexpected decoder projection")
    name = f"fc2_{layer}"
    digests = [[] for _ in range(4)]
    with ExitStack() as stack:
        files = [stack.enter_context((root/f"{name}.{s}").open("xb")) for s in range(4)]
        for row in range(0, 2048, 128):
            parent = bytes(32)
            for stage, body in enumerate(encode_stripe(weight[:, row:row+128].T)):
                blob = frame(name, row, 512, stage, parent, body, checksum)
                files[stage].write(blob)
                parent = sha256(blob).digest()
                digests[stage].append(parent.hex())
    return digests


class StageBands:
    """At startup admit W4; later read exactly one selected W6 extent, with no cache."""

    def __init__(self, root, layer, digests, *, direct=True, checksum=crc32c):
        if (layer not in range(6) or len(digests) != 4 or
                any(len(s) != 16 or any(len(v) != 64 for v in s) for s in digests)):
            raise ValueError("unexpected fc2 manifest")
        self.root, self.name, self.direct = root, f"fc2_{layer}", direct
        self.digests, self.checksum = digests, checksum
        self.base = np.empty((2048, 512), "f4")
        self.signed_scale = np.empty_like(self.base)
        with ExitStack() as stack:
            files = [stack.enter_context((root/f"{self.name}.{s}").open("rb")) for s in (0, 1)]
            for j in range(16):
                bodies = [self.body(files[s].read(frame_size(512, s)), j, s) for s in (0, 1)]
                sl = slice(j*128, (j+1)*128)
                self.base[sl] = decode_stripe(bodies, 512)
                scale = np.frombuffer(bodies[0], "<f2", count=512).astype("f4")[:, None]
                raw = np.frombuffer(bodies[0], "u1", offset=1024)
                sign = (raw[:, None] >> np.array([1, 3, 5, 7], "u1")) & 1
                self.signed_scale[sl] = (scale*(1-2*sign.astype("i1").reshape(-1, 128))).reshape(128, 512)
            if any(f.read(1) for f in files):
                raise ValueError("trailing base data")

    def body(self, blob, j, stage):
        if sha256(blob).hexdigest() != self.digests[stage][j]:
            raise ValueError("frame differs from sealed manifest")
        parent = bytes.fromhex(self.digests[stage-1][j]) if stage else bytes(32)
        return unframe(blob, self.name, j*128, 512, stage, parent, self.checksum)

    @staticmethod
    def direct_read(fd, buf, offset):
        return os.preadv(fd, [buf], offset)

    def fetch(self, band):
        if type(band) is not int or band not in range(8):
            raise ValueError("invalid Marian band")
        size = frame_size(512, 2)
        offset = band*2*size
        flags = os.O_RDONLY | os.O_NOFOLLOW
        if self.direct:
            if not hasattr(os, "O_DIRECT"):
                raise RuntimeError("required O_DIRECT not supported")
            flags |= os.O_DIRECT
        try:
            fd = os.open(self.root/f"{self.name}.2", flags)
        except FileNotFoundError:
            return None, []
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size != 16*size:
                raise ValueError("unexpected residual file")
            if self.direct:
                with mmap.mmap(-1, 2*size) as buf:
                    if self.direct_read(fd, buf, offset) != 2*size:
                        raise ValueError("short direct read")
                    blob = buf[:]
            else:
                blob = os.pread(fd, 2*size, offset)
        finally:
            os.close(fd)
        bodies = [self.body(blob[k*size:(k+1)*size], band*2+k, 2) for k in (0, 1)]
        return b"".join(bodies), [(offset, len(blob))]
