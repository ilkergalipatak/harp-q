"""Experimental HQLANE-PAIR-1 physical layout; packets retain their original identities."""
from hashlib import sha256
import struct

PARENT, MIDDLE = 327680, 139264
INDEX = struct.Struct("<II32s32s32s")


def extent(row, stages):
    """Aligned (offset, length) for a group of eight stripes at a legal prefix."""
    if row % 8 or not 0 <= row <= 3576 or stages not in (1, 2):
        raise ValueError("invalid stripe-group or unsupported prefix")
    return row*(PARENT+MIDDLE), 8*(PARENT if stages == 1 else PARENT+MIDDLE)


def verify_group(index, row, stage, data, stripe_bytes, crc):
    if (stage not in (0, 1) or row < 0 or row % 8 or stripe_bytes <= 0
            or len(index) < (row+8)*INDEX.size or len(data) != 8*stripe_bytes):
        raise ValueError("invalid group")
    for j in range(8):
        c0, c1, h0, h1, parent = INDEX.unpack_from(index, (row+j)*INDEX.size)
        body = data[j*stripe_bytes:(j+1)*stripe_bytes]
        if h0 != parent or crc(body) != (c0,c1)[stage] or sha256(body).digest() != (h0,h1)[stage]:
            raise ValueError("stripe checksum or dependency mismatch")


class GroupCursor:
    """One outstanding group; fetch and authenticate are supplied by the backing store."""
    def __init__(self, fetch, check):
        self.fetch, self.check, self.pending = fetch, check, None

    def base(self, row):
        extent(row, 1)
        if self.pending is not None:
            raise ValueError("previous group not consumed")
        self.fetch(row, 0)
        return self.check(row, 0)

    def read(self, stage, row):
        extent(row, 2)
        if stage == 0 and self.pending is None:
            self.fetch(row, 0, together=True)
            parent = self.check(row, 0)
            self.pending = row
            return parent
        if stage != 1 or self.pending != row:
            raise ValueError("unmatched stage request")
        middle = self.check(row, 1)
        self.pending = None
        return middle
