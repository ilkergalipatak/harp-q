import unittest
from harpq.wmt_panel import paired, select


class WmtPanelTests(unittest.TestCase):
    def test_resampling_unit_is_document_and_nll_weights_each_target(self):
        a=paired(["a","a","b"],[1,4,5],[1,4,5],[0,0,0])
        self.assertEqual((a["delta_nll"],a["upper95_nll"],a["documents"]),(1,1,2))
        with self.assertRaises(ValueError):paired(["a"],[0],[1],[0])

    def test_document_round_robin_order_and_explicit_exclusions(self):
        def row(i,d):
            return dict(lp="en-de_DE",segment_id=str(i),document_id=d,domain="news",
                        source="en"+str(i),target="de"+str(i),is_bad_source=False)
        rows=[row(i,str(i%4)) for i in range(16)]
        rows += [dict(row(16,"a"),is_bad_source=True),dict(row(17,"a"),source=""),
                 dict(row(18,"a"),target="de0"),dict(row(19,"a"),source="long")]
        def encode(text,target):return [1,0] if text!="long" else [1]*513
        panel,counts=select(rows,encode,6,4)
        self.assertEqual(select(rows[::-1],encode,6,4),(panel,counts))
        self.assertEqual(len({r["doc"] for r in panel[:4]}),4)
        self.assertEqual(counts,dict(total=20,bad=1,empty=1,duplicate=1,overlength=1,eligible=16))
        with self.assertRaises(ValueError):select(rows,encode,6,5)
