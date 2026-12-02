import hashlib
from pathlib import Path
import tempfile
import unittest

from harpq.thin_common import certify, checked_read, extents


class ThinCommonTest(unittest.TestCase):
    def test_completed_native_scope_one_page_above_actual_cap_is_never_an_equal_budget_win(self):
        from harpq.thin_step import host_outcome
        cap=1536<<20
        v=host_outcome({"harp":cap-1,"native-a":cap,"native-b":cap+253952},1536)
        self.assertFalse(v["all_within"])
        self.assertEqual(v["overshoot_bytes"],{"native-b":253952})
        self.assertTrue(host_outcome({"harp":cap,"native":cap},1536)["all_within"])
        with self.assertRaises(ValueError):host_outcome({"native":0},1536)

    def test_host_ceiling_requires_requested_real_limits_and_no_swap(self):
        from harpq.thin_step import host_limit
        self.assertEqual(host_limit("1536",[1536<<20,0]),1536)
        for label,actual in (("4096",[1536<<20,0]),("1536",[4096<<20,0]),
                             ("1536",[1536<<20,1]),("3072",[3072<<20,0])):
            with self.assertRaises(ValueError):host_limit(label,actual)

    def setUp(self):
        self.rows = {"k": [0,"|u1",[128,144],"Q4_K",[128,256]],
                     "norm": [18432,"<f4",[512],"F32",[512]]}
        self.body = bytes(range(256))*80

    def test_pack_identity_binds_individual_extent_without_reading_others_at_runtime(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"pack"
            p.write_bytes(self.body)
            catalog=extents(self.rows,20480,alignment=2048)
            seals=certify(p,catalog,hashlib.sha256(self.body).hexdigest())
            self.assertEqual(set(seals),set(self.rows))
            consumed=[]
            def read(off,buf):
                consumed.append((off,len(buf)))
                buf[:]=self.body[off:off+len(buf)]
                return len(buf)
            buf=bytearray(4096)
            result=checked_read(read,buf,catalog["norm"],seals["norm"])
            self.assertEqual(bytes(result),self.body[18432:])
            self.assertEqual(consumed,[(18432,2048)])
            for wrong in (seals["k"],"00"*32):
                with self.assertRaises(ValueError): checked_read(read,buf,catalog["norm"],wrong)
            with self.assertRaises(OSError): checked_read(lambda o,v:0,buf,catalog["norm"],seals["norm"])
            with self.assertRaises(ValueError): certify(p,catalog,"00"*32)

    def test_rejects_gaps_overlaps_wrong_block_geometry_and_unaligned_direct_reads(self):
        for field,bad in ((0,4096),(1,"<f4"),(2,[1,18432]),(3,"F32"),(4,[128,512])):
            row=list(self.rows["k"]);row[field]=bad
            with self.subTest(field=field),self.assertRaises(ValueError):
                extents(dict(self.rows,k=row),20480,alignment=2048)
        with self.assertRaises(ValueError):extents(self.rows,20480)
        with self.assertRaises(ValueError):extents(self.rows,24576,alignment=2048)

    def test_full_forward_requires_actual_common_io_budget_and_original_logits_and_kv(self):
        from harpq.thin_step import verify_step
        expected=["a"*64,"b"*64]
        for j in range(9):
            extra=0 if j in (4,5,6) else 210
            b=(1596+extra)<<20
            r=dict(step=j,common=[2071461888,160],gates=[b,672 if extra else 448],
                   guest=2071461888+b,held=(210<<20) if 3<=j<=6 else 0,
                   reserved=2<<30,kv_bytes=262144*(16+j),hashes=expected,ns=1)
            verify_step(r,j,expected)
            for k,bad in (("guest",r["guest"]-4096),("hashes",expected[::-1]),
                          ("reserved",2561<<20),("common",[2071461888,159]),("kv_bytes",0)):
                with self.subTest(k=k),self.assertRaises(ValueError):
                    verify_step(dict(r,**{k:bad}),j,expected)
