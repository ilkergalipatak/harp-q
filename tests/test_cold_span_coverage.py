import unittest


class ColdCoverageTest(unittest.TestCase):
    def test_partitions_wall_without_summing_overlapping_stage_checks(self):
        from harpq.cold_span_coverage import breakdown
        v=breakdown([(10,20),(30,40)],[(10,16),(14,18)],[(15,20),(25,40)])
        self.assertEqual(v,dict(service=20,checks_only=5,device_only=12,both=3,neither=0))
        for bad in ([(12,12)],[(10,20),(19,23)]):
            with self.assertRaises(ValueError):breakdown(bad,[],[])
