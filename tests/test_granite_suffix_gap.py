import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np


class GraniteSuffixGap(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)

    def test_native_refines_everywhere_except_the_two_frozen_coordinates(self):
        inc = Path(__file__).resolve().parents[1] / "native/src"
        with tempfile.TemporaryDirectory() as tmp:
            obj = str(Path(tmp) / "probe")
            subprocess.run(["c++", "-std=c++17", "-I", str(inc), "-x", "c++", "-", "-o", obj],
                           input=b'''#include <initializer_list>
#include "granite_gap.hpp"
int main(){for(int arm: {-1,0,23})for(int l=0;l<24;++l)for(int p=0;p<32;++p)
 if(granite_gap::refine(arm,l,p)!=(l!=arm || (p!=17 && p!=18)))return 1;
 return granite_gap::layer("early")!=0 || granite_gap::layer("late")!=23 ||
 granite_gap::layer("intact")!=-1 || granite_gap::layer("other")!=-2;}
''', check=True, capture_output=True)
            subprocess.run([obj], check=True)

    def test_reordering_is_not_an_expert_replacement(self):
        from audit_granite_gap import route_counts
        base = np.array([[2, 1], [1, 2], [3, 4]])
        self.assertEqual(route_counts(base, np.array([[2, 1], [2, 1], [3, 6]])),
                         {"exact": 1, "order_only": 1, "membership": 1})

    def test_first_prediction_and_first_consumed_branch_are_different(self):
        from audit_granite_gap import first_diff
        self.assertEqual(first_diff([9, 7, 8], [9, 2, 8]), 1)
        self.assertEqual(first_diff([3, 9, 7], [3, 9, 2]), 2)
        self.assertIsNone(first_diff([1], [1]))

    def test_future_input_branch_does_not_excuse_an_earlier_control_difference(self):
        from audit_granite_gap import common_prefix
        def row(values):
            x=np.array([values],dtype="<f4")
            return dict(inputs=x,z=x.copy(),ids=x.copy(),tr=x.copy())
        before=row([0,1,2]);matched=row([0,1,3])
        common_prefix(before,matched,0)
        matched["z"][0,1]=4
        with self.assertRaises(ValueError):common_prefix(before,matched,0)

    def test_replication_exhausts_two_waves_and_never_reuses_warmups(self):
        from run_granite_gap import panel
        selected=[(wave,row) for i in range(8) for wave,start,_,_ in [panel(i)]
                  for row in (start,start+1)]
        self.assertEqual(selected,[(wave,row) for wave in range(2) for row in range(2,10)])
        for i in (-1,8):
            with self.assertRaises(ValueError):panel(i)

    def test_same_tokens_do_not_imply_same_scores_or_reads(self):
        from audit_granite_gap import compare
        def arm(score, routes, file_bytes):
            return dict(z=np.array([[score]], dtype="<f4"), ids=np.array([[[routes]]]),
                        inputs=np.array([[5]]),bill=np.array([[[file_bytes, 4]]]),guest=np.array([[8]]))
        result=compare(arm([2,1], [3,0], 10), arm([3,0], [2,0], 7), 0)
        self.assertIsNone(result["first_prediction_diff"])
        self.assertIsNone(result["first_consumed_diff"])
        self.assertEqual(result["changed_scores"], [2])
        self.assertEqual(result["routes"][0]["membership"], 1)
        self.assertEqual(result["delta_expert_file_h2d"], [[3,0]])

    def test_panel_separates_matched_recovery_from_free_branch_and_local_bytes(self):
        from summarize_granite_gap import case_summary
        def contrast(restored,changed):
            return {"changed_scores":[0]*17+[1,1]+[0 if restored else 2]*13,
                    "changed_predictions":[18] if changed else [],
                    "first_consumed_diff":19 if changed else None,
                    "routes":[dict(order_only=1,membership=2)]*32,
                    "delta_expert_file_h2d":[[0,0]]*17+[[-10,-4]]*2+[[3,1]]*13}
        r=case_summary(dict(free=contrast(False,True),same_inputs=contrast(True,False)),3)
        self.assertEqual((r["matched_restored_rows"],r["free_restored_rows"],r["branched_at"]), (13,0,19))
        self.assertEqual(r["free_request_bytes"],[19,5])
        self.assertEqual(r["free_gap_bytes"],[-20,-8])

    def test_parent_reads_and_uploads_depend_on_different_cache_tiers(self):
        from summarize_granite_gap import traffic_bridge
        # Three net disk reads, two supplied by RAM->disk changes, one by GPU->disk.
        x=traffic_bridge([3,-1,-2],[2588672,-294912])
        self.assertEqual(x,{"disk_parent_delta":3,"h2d_parent_delta":1})
        with self.assertRaises(ValueError):traffic_bridge([3,-1,-2],[2588672,0])
