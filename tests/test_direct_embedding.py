import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from harpq.direct_embedding import DirectRows, row_spans
from harpq.embedding_rows import NAME,seal_rows


class DirectEmbeddingTests(unittest.TestCase):
    def test_unaligned_adjacent_duplicate_and_last_row(self):
        self.assertEqual(row_spans((2,0,2,1,5),128,16384),
                         ((0,53248),(81920,102400)))

    def test_authorize_exactly_one_gather_and_charge_eof_padding(self):
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'file';idx=Path(tmp)/'index';width=4096
            head=json.dumps({NAME:dict(dtype='F32',shape=[4,1024],data_offsets=[0,16384])}).encode()
            raw=b''.join(bytes([k])*width for k in range(4))
            src.write_bytes(struct.pack('<Q',len(head))+head+raw)
            digest=hashlib.sha256(src.read_bytes()).hexdigest()
            pin=seal_rows(src,idx,digest,(4,1024))
            # Portable storage double. Actual O_DIRECT and preadv are tested separately on ext4.
            class Portable(DirectRows):
                @staticmethod
                def _open(path):return path.open('rb',buffering=0)
                @staticmethod
                def _read(fd,buf,start):
                    data=os.pread(fd,len(buf),start);buf[:len(data)]=data;return len(data)
            with Portable(src,idx,pin,digest,(4,1024)) as s:
                ids=[3,2,3];ticket=s.request(ids)
                self.assertEqual(ticket.quote,12288)
                with self.assertRaises(RuntimeError):s.gather(ids)
                with ticket:
                    with self.assertRaises(ValueError):s.gather([2,3,3])
                    self.assertEqual(ticket.charged,0)
                    self.assertEqual(s.gather(ids),raw[3*width:]+raw[2*width:])
                    with self.assertRaises(RuntimeError):s.gather(ids)
                self.assertEqual(ticket.charged,ticket.quote)
                self.assertEqual(ticket.returned,src.stat().st_size-2*width)
                with self.assertRaises(RuntimeError),ticket:pass
                with self.assertRaises(RuntimeError),s.request([0]):pass
                with src.open('r+b') as f:f.seek(-1,2);f.write(b'!')
                with self.assertRaisesRegex(ValueError,'integrity'),s.request([3]):s.gather([3])
                with s.request([0]):self.assertEqual(s.gather([0]),raw[:width])
