from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from harpq.qleaf import build_table, LeafIndex, costs, read_selected, open_pages, optional_catalog


class DetachedPages(unittest.TestCase):
    def test_only_selected_extents_missing_residual_and_corruption(self):
        pages=[bytes([i])*4096 for i in range(32)]
        parents=[sha256(b"w4").digest()];layout="a"*64
        raw=build_table("up",layout,parents,pages)
        index=LeafIndex(raw,sha256(raw).hexdigest(),"up",layout,128)
        with TemporaryDirectory() as t:
            p=Path(t)/"optional";buf=memoryview(bytearray(3*4096))
            self.assertIsNone(optional_catalog(p,"0"*64,"up",layout,128))
            self.assertIsNone(open_pages(p,32,direct=False))
            p.write_bytes(b"corrupt")
            with self.assertRaises(ValueError):optional_catalog(p,sha256(raw).hexdigest(),"up",layout,128)
            p.write_bytes(b"".join(pages))
            fd=open_pages(p,32,direct=False)
            try:
                self.assertEqual(read_selected(fd,buf,[1,2,7],index,parents),2)
                self.assertEqual(bytes(buf),pages[1]+pages[2]+pages[7])
                with self.assertRaises(ValueError):read_selected(fd,buf,[1,1,7],index,parents)
            finally:os.close(fd)
            p.write_bytes(b"".join(pages[:7]+[pages[0]]+pages[8:]))
            fd=open_pages(p,32,direct=False)
            try:
                with self.assertRaises(ValueError):read_selected(fd,buf,[1,2,7],index,parents)
            finally:os.close(fd)

    def test_page_is_bound_to_parent_identity_and_coordinate(self):
        bodies=[bytes([i])*4096 for i in range(32)]
        parent=sha256(b"real verified W4 frame").digest()
        layout=sha256(b"layout").hexdigest()
        table=build_table("up",layout,[parent],bodies)
        ix=LeafIndex(table,sha256(table).hexdigest(),"up",layout,128)
        self.assertEqual(ix.verify(3,parent,bodies[3]),bodies[3])
        for other,body in [(bytes(32),bodies[3]),(parent,bodies[2]),(parent,bodies[3][:-1])]:
            with self.assertRaises(ValueError):ix.verify(3,other,body)
        with self.assertRaises(ValueError):LeafIndex(table,"0"*64,"up",layout,128)
        with self.assertRaises(ValueError):LeafIndex(table,sha256(table).hexdigest(),"gate",layout,128)

    def test_table_charge_rounded_up_before_reading_first_residual(self):
        size,cold,warm=costs(14336)
        self.assertEqual(warm,924)
        self.assertEqual(cold,891)
        self.assertTrue(32*4096<size<=33*4096)
