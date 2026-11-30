import tempfile
import unittest
from pathlib import Path
from hashlib import sha256
import numpy as np
from harpq import granite_rtn_wire as wire
from harpq.anchor_packets import frame as legacy_frame
from harpq.granite_progressive import write_matrix
from harpq.granite_rtn_anchor import encode


class RtnWireTests(unittest.TestCase):
    def test_bill_distinguishes_joint_policy_and_codec_at_both_depths(self):
        from harpq.granite_selected import check_io
        ids=list(range(8))
        for quota,expected in ((2,(291,252)),(8,(354,306))):
            high=ids[:quota]
            rows=[[[e,4 if e in high else 3,*wire.projection_bill(part,4 if e in high else 3)] for e in ids]
                  for part in ("input","output")]
            self.assertEqual(tuple(24*check_io(ids,high,rows,quota,pricing=wire.projection_bill)),
                             tuple(x<<20 for x in expected))
            with self.assertRaises(ValueError):check_io(ids,high,rows,quota)

    def test_authenticated_prefix_read_and_suffix_gap_without_legacy_reinterpretation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);w=np.arange(128*256,dtype="f4").reshape(128,256)
            m=write_matrix(root,"exp",w,encoder=wire.bodies,framer=wire.frame)
            r=wire.Reader(root,{"exp":m},direct=False);buf=np.zeros(r.max_payload,"u1")
            for d in range(1,5):
                used,file,compact=r.load("exp",d,buf)
                self.assertEqual(buf[:compact].tobytes(),b"".join(p.body for p in encode(w)[:d]))
                self.assertEqual((used,file),(d,sum(m["size"][:d])))
            (root/"exp.2").unlink()
            self.assertEqual(r.load("exp",4,buf)[0],2)
            self.assertEqual(wire.frame_size(512,0)%4096,0)
            legacy=legacy_frame("exp",0,256,1,b"x"*32,bytes(32*256))
            with self.assertRaises(ValueError):wire.unframe(legacy,"exp",0,256,1,b"x"*32)

    def test_integrity_not_only_whole_file_sha_and_metadata_roundtrip(self):
        body=bytes(wire.length(128,1));parent=b"z"*32
        blob=wire.frame("l01_e00_output",128,128,1,parent,body)
        self.assertEqual(wire.unframe(blob,"l01_e00_output",128,128,1,parent),body)
        for b,name,row,par in ((blob,"wrong",128,parent),(blob,"l01_e00_output",0,parent),
                (blob,"l01_e00_output",128,sha256(blob).digest()),
                (blob[:-1]+b"x","l01_e00_output",128,parent)):
            with self.assertRaises(ValueError):wire.unframe(b,name,row,128,1,par)
