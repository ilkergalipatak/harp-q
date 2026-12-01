import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
try:
    from granite_causal64 import audit_bits
finally:
    sys.path.pop(0)


class CausalBitsTest(unittest.TestCase):
    def test_repair_requires_every_boundary_and_an_effective_control_per_seed(self):
        from granite_causal64 import repair_exact, SEEDS, FRESH
        def panel(ok=True, early=0, late=100):
            return dict(chain={"first":None if ok else [1,2,3,"q",0]},
                        control={"early":{"prob":[early,100]},"late":{"prob":[late,100]}})
        items={str(s):panel() for s in (*SEEDS,*FRESH)}
        self.assertTrue(repair_exact(items,0))
        self.assertFalse(repair_exact(items,1))
        self.assertFalse(repair_exact(dict(list(items.items())[:3]),0))
        for changed in (panel(False),panel(early=1),panel(late=0)):
            self.assertFalse(repair_exact({**items,str(FRESH[1]):changed},0))

    def test_counts_signed_zero_and_first_divergence_at_late_position(self):
        rows = [(1,0,32),(1,0,33)]
        count=lambda n:1024+512+2*16*n+1024
        size=sum(count(n) for _,_,n in rows)
        ref=bytearray(2*size); got=ref.copy()
        got[2*(count(32)+1024+512+16*33)+1]=128
        result=audit_bits(io.BytesIO(ref),io.BytesIO(got),rows)
        self.assertEqual(result['late']['prob'][0],1)
        self.assertEqual(result['early']['prob'][0],0)
        self.assertEqual(result['first'],[1,0,33,'prob',0])

    def test_rejects_partial_or_trailing_streams(self):
        for a,b,rows in ((b'a',b'',[]),(b'',b'b',[]),(b'',b'',[(1,0,1)])):
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                audit_bits(io.BytesIO(a),io.BytesIO(b),rows)
