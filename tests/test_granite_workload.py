import unittest
from harpq.granite_workload import choose


class WorkloadTests(unittest.TestCase):
    def test_frozen_strata_reject_duplicates_and_specials(self):
        stream=list(range(256));old=[stream[32:39],stream[100:112]]
        starts,rows=choose(stream,old,{0,31,120},16)
        self.assertEqual((starts,rows),choose(stream,old,{0,31,120},16))
        self.assertEqual(len(set(map(tuple,rows))),16)
        for j,(s,row) in enumerate(zip(starts,rows,strict=True)):
            self.assertLessEqual(j*16,s);self.assertLessEqual(s+4,(j+1)*16)
            self.assertEqual(row,stream[s:s+4]);self.assertFalse(set(row)&{0,31,120})
            self.assertFalse(any(row==r[i:i+4] for r in old for i in range(len(r)-3)))

    def test_no_silent_substitution_of_a_missing_stratum(self):
        with self.assertRaises(ValueError):choose([4]*128,[],set(),16)
