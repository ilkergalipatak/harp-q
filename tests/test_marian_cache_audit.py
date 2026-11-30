import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_marian_cache import verify_sentence
from harpq.marian_band_cache import CODE, FRAME_PAIR, receipt


class CacheAuditTests(unittest.TestCase):
    def test_missing_optional_residual_can_be_reported_without_qualifying_as_a_cache_win(self):
        bands=bytes(range(6))
        original=dict(id="cold",ids=[9],capped=False,bands=bands.hex())
        events=[[3,-1,0,0]]+[[0,b*FRAME_PAIR,FRAME_PAIR,CODE] for b in range(1,6)]
        got={**original,**receipt(bands,events)}
        self.assertEqual(got["sources"],"03"+"00"*5)
        self.assertEqual(got["file_h2d"],[5*FRAME_PAIR,5*CODE])
        with self.assertRaises(ValueError):verify_sentence(original,got,bands,"wide",False)
        events[0]=[3,0,0,0]
        with self.assertRaises(ValueError):receipt(bands,events)

    def test_reject_right_output_and_sums_with_wrong_source_or_hidden_transfer(self):
        bands=bytes(range(6))*2
        original=dict(id="a",ids=[5,0],capped=False,bands=bands.hex())
        events=[[0,b*FRAME_PAIR,FRAME_PAIR,CODE] for b in range(6)]+[[2,-1,0,0]]*6
        got={**original,**receipt(bands,events)}
        self.assertEqual(verify_sentence(original,got,bands,"narrow",False),bytes(6)+bytes([2])*6)
        for key,value in (("sources","02"*6+"00"*6),("ranges_sha","0"*64),("file_h2d",[245760,0]),
                          ("capped",True),("ids",[5,1]),("bands",(bands[::-1]).hex())):
            with self.assertRaises(ValueError):verify_sentence(original,{**got,key:value},bands,"narrow",False)
        teacher={**original,"loss":[.5,.25]}
        with self.assertRaises(ValueError):
            verify_sentence(teacher,{**got,"loss":[.5,.25000000000000006]},bands,"narrow",True)
