import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from joint_row_audit import check_step


class JointRowsTests(unittest.TestCase):
    def test_charge_shared_pages_before_highest_fitting_prefix(self):
        ids=[9,8,9]
        record=dict(prefix=2,quotes=[4096,8192,12288,16384],charged=8192,completed=8192,
                    combined_quotes=[40960,45056,49152,53248],combined_charged=45056,
                    row_io=dict(quoted=36864,charged=36864,returned=36864),fallback_projections=0,
                    columns=3,members=[0],phase='prompt')
        step=dict(ids=ids,row_bytes=32768,counts=dict(ssd_physical=8192),ledger=record)
        self.assertEqual(check_step(step,True,49151,'prompt'),45056)
        for field,value in [('combined_charged',40960),('prefix',3),('charged',4096),
                            ('combined_quotes',[40960,45056,45056,53248]),('row_io',dict(quoted=32768,charged=32768,returned=32768))]:
            changed=copy.deepcopy(step);changed['ledger'][field]=value
            with self.assertRaises(ValueError):check_step(changed,True,49151,'prompt')
