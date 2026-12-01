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
