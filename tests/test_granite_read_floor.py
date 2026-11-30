import unittest
from harpq.granite_read_floor import reads_for, validate_token


class ReadFloorTests(unittest.TestCase):
    def test_only_cold_stages_or_requested_suffix(self):
        size=[8192,4096,4096,4096]
        self.assertEqual(reads_for(size,(3,"disk",16384)),[0,1,2])
        for t in ("gpu","ram"):
            self.assertEqual(reads_for(size,(3,t,0)),[])
            self.assertEqual(reads_for(size,(4,t,4096)),[3])
        with self.assertRaises(ValueError):reads_for(size,(4,"gpu",20480))
        with self.assertRaises(ValueError):reads_for(size,(3,"unknown",0))

    def test_independent_audit_rejects_a_missing_open_even_if_bytes_match(self):
        token = [[3, 3, "disk", 16384, 10], [4, 4, "gpu", 4096, 10]]
        self.assertEqual(validate_token([91, 4, 20480], token), 91)
        for bad in ([0, 4, 20480], [91, 3, 20480], [91, 4, 16384]):
            with self.assertRaises(ValueError):
                validate_token(bad, token)
