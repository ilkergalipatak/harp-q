import unittest


class ParentCopyTest(unittest.TestCase):
    def test_charge_both_parent_copies_once_to_the_actual_alternating_slot(self):
        from harpq.parent_copy_spans import charge
        log=[[0,0,0,2621440,1,4],[0,1,0,1114112,5,7],[0,2,2,983040,8,9],
             [8,0,1,2621440,10,15],[8,1,1,1114112,16,22],[8,2,2,983040,23,29]]
        self.assertEqual(charge(log,False,layers=1,groups=2),([8,8,7],[5242880,2228224,1966080]))
        for bad in (log[1:],log+[log[-1]],[[0,0,1,2621440,1,4],*log[1:]],
                    [*log[:1],[0,1,0,1114112,3,7],*log[2:]]):
            with self.assertRaises(ValueError):charge(bad,False,layers=1,groups=2)
        with self.assertRaises(ValueError):charge(log,True,layers=1,groups=2)
