from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zlib
from harpq.granite_compact_pair import lengths,describe,read_pair,arena


class CompactGranite(unittest.TestCase):
    def test_prefix_fallback_and_integrity(self):
        # CRC implementation injected; evidence uses pinned native CRC32C.
        parts=[bytes([s+1])*sum(lengths(s)) for s in range(4)]
        rec=describe(1,2,parts,zlib.crc32);raw=b''.join(parts);buf=arena()
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'pair'
            def read(depth=4,directory=rec):return read_pair(p,1,2,directory,depth,buf,zlib.crc32,direct=False)
            p.write_bytes(raw)
            for d in range(1,5):
                got,n,img=read(d);self.assertEqual((got,n),(d,sum(map(len,parts[:d]))))
                self.assertEqual(bytes(img),raw[:n])
            for d in range(1,4):
                p.write_bytes(b''.join(parts[:d]));self.assertEqual(read()[0],d)
            for bad in (b'',raw[:-1],parts[0]+parts[2]+parts[3],bytes([raw[0]^4])+raw[1:]):
                p.write_bytes(bad)
                with self.assertRaises(ValueError):read()
            p.write_bytes(raw);bad=deepcopy(rec);bad[2]['parent']='00'*32
            with self.assertRaises(ValueError):read(4,bad)
            with self.assertRaises(ValueError):read_pair(p,1,3,rec,4,buf,zlib.crc32,direct=False)
            p.unlink()
            with self.assertRaises(FileNotFoundError):read()
