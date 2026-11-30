import unittest
from harpq.granite_workload import history_exclusions


class ExclusionTests(unittest.TestCase):
    def test_exclude_entire_prior_generated_history(self):
        raw=(' '.join(str(i) for i in range(32))+'\n').encode()
        self.assertEqual(history_exclusions(raw*10),[list(range(32))]*10)
        for bad in (raw*9,raw*11,raw.replace(b'31',b'49152')*10,raw.replace(b' 31',b'')*10):
            with self.assertRaises(ValueError):history_exclusions(bad)
