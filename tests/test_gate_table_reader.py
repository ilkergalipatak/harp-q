import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from harpq.anchor_packets import encode_stripe, frame
from harpq.gate_table_wire import make_tail, sidecar
from harpq.integrity import crc32c


class GateReaderTest(unittest.TestCase):
    def setUp(self):
        from harpq.gate_table_reader import GateReader
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        raw = np.arange(160, dtype='<f2').tobytes()
        self.pin = sha256(raw).hexdigest()
        self.page = sidecar(raw)
        (self.root/'table.page').write_bytes(self.page)
        self.parts = encode_stripe(np.ones((128, 128), 'f4'))
        files = []
        parent = bytes(32)
        for s, part in enumerate(self.parts):
            args = ('q', 0, 128, s, parent, part)
            b = frame(*args) if s < 2 else make_tail(*args, self.pin, crc32c)
            files.append(b)
            parent = sha256(b).digest()
            (self.root/f'q.{s}').write_bytes(b)
        sizes = list(map(len, files))
        self.reader = GateReader(self.root, {'q': dict(shape=[128, 128], size=sizes,
                                 sha=[sha256(b).hexdigest() for b in files])},
                                 table_pin=self.pin, page_pin=sha256(self.page).hexdigest(), direct=False)
        self.out = np.empty(self.reader.max_payload, 'u1')

    def test_read_cold_table_only_on_demand_and_reuse_admitted_value(self):
        r = self.reader
        for d, charge in [(1, 0), (2, 0), (3, 4096), (4, 0)]:
            before = r.table_bytes
            used, size, sent = r.load('q', d, self.out)
            self.assertEqual((used, size), (d, sum(r.index['q']['size'][:d])))
            self.assertEqual(r.table_bytes-before, charge)
            self.assertEqual(self.out[:sent].tobytes(), b''.join(self.parts[:d]))
        self.assertEqual(r.table.tobytes(), np.arange(160, dtype='<f2').tobytes())

    def test_missing_table_does_not_touch_present_corrupt_upper_stage(self):
        (self.root/'table.page').unlink()
        (self.root/'q.2').write_bytes(b'bad')
        self.assertEqual(self.reader.load('q', 4, self.out)[0], 2)
        self.assertEqual(self.reader.table_bytes, 0)

    def test_missing_middle_stops_dependency_and_bad_table_is_not_absence(self):
        (self.root/'q.2').unlink()
        (self.root/'q.3').write_bytes(b'bad')
        (self.root/'table.page').write_bytes(bytes(4096))
        with self.assertRaises(ValueError):
            self.reader.load('q', 4, self.out)
        (self.root/'table.page').write_bytes(self.page)
        self.assertEqual(self.reader.load('q', 4, self.out)[0], 2)
        (self.root/'q.1').unlink()
        self.assertEqual(self.reader.load('q', 4, self.out)[0], 1)
