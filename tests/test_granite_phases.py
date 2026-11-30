import unittest
from harpq.granite_phases import phases


class PhaseTests(unittest.TestCase):
    def test_disjoint_host_times_and_separate_device_timeline(self):
        result=phases(1000,[380,350,400,50,30,100,384,240])
        self.assertEqual(result,dict(file_read=350,file_metadata=30,validate=350,
            assemble=50,h2d_call=100,other_host=120,wall=1000,
            terminal_parent=30,project_stream=240))

    def test_reject_unaccounted_double_count_and_missing_projections(self):
        for data in ([40,41,20,1,1,1,384,5],[40,20,20,10,11,1,384,5],
                     [80,70,20,10,2,1,384,5],[40,30,20,10,2,1,383,5]):
            with self.assertRaises(ValueError):phases(100,data)
