"""HQGT stage reader. A missing optional table is a valid W4 fallback."""
from hashlib import sha256
import os
import stat

from .anchor_native import CompactReader
from .anchor_packets import unframe
from .gate_table_wire import open_sidecar, open_tail


class GateReader(CompactReader):
    def __init__(self, root, index, *, table_pin, page_pin, **kwargs):
        super().__init__(root, index, **kwargs)
        self.table_pin, self.page_pin = table_pin, page_pin
        self.table = None
        self.table_bytes = 0

    def unframe(self, blob, name, row, cols, stage, parent, checksum):
        if stage < 2:
            return unframe(blob, name, row, cols, stage, parent, checksum)
        return open_tail(blob, name, row, cols, stage, parent, self.table_pin, checksum)

    def _admit_table(self):
        if self.table is not None:
            return True
        flags = os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECT if self.direct else 0)
        try:
            fd = os.open(self.root/'table.page', flags)
        except FileNotFoundError:
            return False
        with os.fdopen(fd, 'rb', buffering=0) as f:
            info = os.fstat(fd)
            buf = memoryview(self.raw)[:4096]
            if not stat.S_ISREG(info.st_mode) or info.st_size != 4096 or f.readinto(buf) != 4096:
                raise ValueError('invalid direct table page')
        self.table_bytes += 4096
        page = bytes(buf)
        if sha256(page).hexdigest() != self.page_pin:
            raise ValueError('table page digest mismatch')
        self.table = open_sidecar(page, self.table_pin)
        return True

    def load(self, name, depth, out, *, before_write=None):
        if type(depth) != int or depth not in range(1,5):
            raise ValueError('invalid HQGT depth')
        used, disk, n = super().load(name, min(depth, 2), out, before_write=before_write)
        if depth <= 2 or used != 2 or not self._admit_table():
            return used, disk, n
        parents = self.receipts[name, 1, self.index[name]['sha'][1]]
        used, extra, m = self._read_range(name, 2, depth, out[n:], parents)
        return used, disk + extra, n + m
