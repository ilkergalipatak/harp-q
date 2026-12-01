import unittest
from harpq.decode_queue import decision


class DecodeQueue(unittest.TestCase):
    def test_every_block_and_tail_must_win_against_the_same_control(self):
        s={'mean':4.,'p95':5.};q={'mean':3.,'p95':3.};f={'mean':2.,'p95':2.}
        rows=[dict(serial=s,queue=q,full=f) for _ in range(3)]
        self.assertTrue(decision(rows)['advance'])
        self.assertFalse(decision(rows)['beats_full'])
        rows[1]['queue']={'mean':3.,'p95':4.8}
        self.assertFalse(decision(rows)['advance'])
        with self.assertRaises(ValueError):decision(rows[:2])
        rows[0]['serial']={'mean':float('nan'),'p95':3.}
        with self.assertRaises(ValueError):decision(rows)
