from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try: from granite_clock_content import rehydrate
finally: sys.path.pop(0)


class ContentTests(unittest.TestCase):
    def test_reorder_whole_requests_and_authenticate_both_ends(self):
        data=bytes(range(30));order=[0,1,*range(9,1,-1)]
        target=b''.join(data[3*i:3*i+3] for i in order)
        def digest(v):return sha256(v).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/'baseline';dst=Path(tmp)/'clock';src.write_bytes(data)
            for source,observed,order_ in ((digest(b'x'),digest(target),order),
                                           (digest(data),digest(data),order),
                                           (digest(data),digest(target),[0]*10)):
                with self.assertRaises(ValueError):rehydrate(src,dst,3,order_,source,observed)
                self.assertFalse(dst.exists())
            rehydrate(src,dst,3,order,digest(data),digest(target))
            self.assertEqual(dst.read_bytes(),target)
            with self.assertRaises(FileExistsError):rehydrate(src,dst,3,order,digest(data),digest(target))
            self.assertEqual(src.read_bytes(),data)
