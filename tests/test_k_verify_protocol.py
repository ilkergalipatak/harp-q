import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from launch_k_verify import jobs,long_choice


class VerifyProtocol(unittest.TestCase):
    def test_every_pair_has_a_reverse_order_in_a_separate_repetition(self):
        for mode,base,gibs,arms in (("pairs",None,(2,4),{"serial","chunks"}),
                                    ("overlap","chunks",(2,),{"chunks","ahead"})):
            rows=list(jobs(mode,base))
            if mode=="overlap":self.assertEqual(rows.pop(),("look-negative-4",4,0,"ahead"))
            self.assertEqual(len(rows),len(gibs)*8)
            self.assertEqual(len(set(t[0] for t in rows)),len(rows))
            for g in gibs:
                for row in (0,1):
                    seq=[arm for _,gib,r,arm in rows if g==gib and r==row]
                    self.assertEqual(set(seq[:2]),arms)
                    self.assertEqual(seq[:2],seq[2:][::-1])

    def test_long_run_cannot_promote_a_failed_or_unrelated_verifier(self):
        p=dict(host_strict=True,warm_io_exact=True,passed=True,kernel="exact")
        s=dict(kernel="exact",control="chunks",passed=False)
        self.assertEqual(long_choice(p,s),("chunks","chunks"))
        self.assertEqual(long_choice(p,{**s,"passed":True}),("chunks","ahead"))
        for a,b in [({**p,"host_strict":False},s),(p,{**s,"kernel":"other"}),
                    ({**p,"passed":False},{**s,"control":"serial"})]:
            with self.assertRaises(ValueError):long_choice(a,b)
