import unittest
from harpq.granite_phases import phases,rows


class PhaseTests(unittest.TestCase):
    def test_trained_frame_mode_has_no_legacy_terminal_rehash(self):
        v=[380,350,400,50,0,100,384,240]
        self.assertEqual(phases(1000,v,certified=True)["validate"],350)
        with self.assertRaises(ValueError):phases(1000,v)
        v[4]=1
        with self.assertRaises(ValueError):phases(1000,v,certified=True)

    def test_disjoint_host_times_and_separate_device_timeline(self):
        result=phases(1000,[380,350,400,50,30,100,384,240])
        self.assertEqual(result,dict(file_read=350,file_metadata=30,validate=350,
            assemble=50,h2d_call=100,other_host=120,wall=1000,
            terminal_parent=30,project_stream=240))

    def test_reject_unaccounted_double_count_and_missing_projections(self):
        for data in ([40,41,20,1,1,1,384,5],[40,20,20,10,11,1,384,5],
                     [80,70,20,10,2,1,384,5],[40,30,20,10,2,1,383,5]):
            with self.assertRaises(ValueError):phases(100,data)

    def test_all_coordinates_required_in_causal_order(self):
        seq=[f'GNA {r} {p} 7' for r in range(10) for p in range(32)]
        self.assertEqual(rows(['another line']+seq,'GNA',1)[-1],[7])
        for bad in (seq[:-1],seq[1:]+seq[:1],seq+[seq[-1]],[seq[0]+' 0']+seq[1:]):
            with self.assertRaises(ValueError):rows(bad,'GNA',1)
