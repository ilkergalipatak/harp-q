import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_checked_store import checked_store_activity


class CheckedStoreActivityTests(unittest.TestCase):
    def setUp(self):
        self.events=[(i,i+1,k,b) for i,(k,b) in enumerate([
            ('gemv',0),('checked_store',0),('finite',0),('h2d',512),
            ('d2h',4),('d2h',4),('d2d',1024),('memset',64)])]
        self.old={'counts':{'d2d':2,'memset':2},'bytes':{'d2d':1536,'memset':68}}
        self.ledger=dict(weight_h2d=512,requests=1,gpu_hits=0,status_d2h=8,chunks=1)

    def test_store_replaces_copy_and_reset_without_dropping_status(self):
        result=checked_store_activity(self.events,self.ledger,1,self.old)
        self.assertEqual((result['checked_stores'],result['input_checks'],result['counts']['d2h']),(1,1,2))

    def test_unchanged_totals_cannot_hide_skipped_store_or_wrong_d2d_size(self):
        for ix,kind,size in [(1,'finite',0),(2,'checked_store',0),(6,'d2d',512),(5,'other_kernel',0)]:
            events=self.events.copy();events[ix]=(ix,ix+1,kind,size)
            with self.subTest(ix=ix), self.assertRaises(ValueError):
                checked_store_activity(events,self.ledger,1,self.old)
