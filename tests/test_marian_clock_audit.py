from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_marian_clock import check_entry, unique_periods


class MarianClockAuditTests(unittest.TestCase):
    def test_clock_must_belong_to_same_output_loss_bytes_and_ranges(self):
        old=dict(id="abc",ids=[0],capped=False,bands="00"*6,file_h2d=[1,2],loss=[0.0])
        got={**old,"clock":dict(begin=5,end=20,calls=[[10,18]])}
        self.assertEqual(check_entry(old,got,5,20),(15,13,[]))
        for bad in (dict(ids=[4]),dict(loss=[-0.0]),dict(file_h2d=[0,2]),dict(id="xyz"),
                    dict(sources="00"),dict(clock=dict(begin=4,end=20,calls=[[10,18]]))):
            with self.assertRaises(ValueError):check_entry(old,{**got,**bad},5,20)

    def test_no_reused_scopes_or_overlapping_workers(self):
        self.assertEqual(unique_periods([("run-a",5,10),("run-b",10,20)]),2)
        for rows in ([("run-a",5,10),("run-a",12,20)],[("run-a",5,11),("run-b",10,20)],
                     [("run-a",5,5)]):
            with self.assertRaises(ValueError):unique_periods(rows)
