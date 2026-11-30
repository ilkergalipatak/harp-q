from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_marian_static import static_io, free_parity, teacher_parity
from harpq.marian_band_cache import CODE,FRAME_PAIR,receipt


class PhysicalStaticAuditTests(unittest.TestCase):
    def test_static_reuse_accounts_the_first_read_once_per_layer_per_sentence(self):
        fixed=[0,4,0,3,5,3];bands=bytes(fixed)*2
        row=dict(ids=[4,0],bands=bands.hex(),**receipt(bands,
            [[0,b*FRAME_PAIR,FRAME_PAIR,CODE] for b in fixed]+[[2,-1,0,0]]*6))
        self.assertEqual(static_io(row,fixed,"narrow"),(6*FRAME_PAIR,6*CODE))
        for bad in ({"sources":"00"*12},{"bands":"00"*12},{"file_h2d":[0,0]}):
            with self.assertRaises(ValueError):static_io({**row,**bad},fixed,"wide")
        folded=dict(ids=[4,0],resident_calls=[2]*6)
        self.assertEqual(static_io(folded,fixed,"folded"),(0,0))
        with self.assertRaises(ValueError):static_io({**folded,"sources":"00"*12},fixed,"folded")

    def test_report_failed_numerics_without_promoting_them(self):
        ref=[dict(id="a",ids=[3,0],capped=False)]
        self.assertFalse(free_parity(ref,[dict(id="a",ids=[2,0],capped=False)])["pass"])
        target=[dict(id="a",top1=[3,0],loss=[.25,.05])]
        base=dict(id="a",ids=[3,0],loss=[.25000001,.05],capped=False)
        self.assertTrue(teacher_parity(target,[base])["pass"])
        for bad in (dict(ids=[4,0]),dict(loss=[.251,.05])):
            self.assertFalse(teacher_parity(target,[{**base,**bad}])["pass"])
        with self.assertRaises(ValueError):teacher_parity(target,[{**base,"loss":[float("nan"),.05]}])
