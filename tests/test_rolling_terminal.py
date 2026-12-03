import unittest


class RollingTerminalTest(unittest.TestCase):
    def test_only_following_groups_within_same_layer_are_credited(self):
        from harpq.rolling_terminal import cover
        rows=[(8*i,9 if i//3%2==0 else 0,i+1) for i in range(12)]
        edges,ns=cover(rows,4,3)
        self.assertEqual(edges,4)
        self.assertEqual(ns,2+3+8+9)
        self.assertEqual(cover([(r,0,p) for r,_,p in rows],4,3),(0,0))
        for invalid in (rows[:-1],list(reversed(rows)),[(r,1,p) for r,_,p in rows]):
            with self.assertRaises(ValueError):cover(invalid,4,3)
