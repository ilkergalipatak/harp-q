import unittest
from harpq.middle_physical_schedule import requests


class PhysicalSchedule(unittest.TestCase):
    def test_terminal_and_whole_high_require_first_use_before_resident_hit(self):
        for j,want in enumerate([(0,1),(0,1),(0,1),(0,1,2),(0,1),(0,1),(0,1),(0,1),(0,1)]):
            self.assertEqual(requests("split",0,j,False,True),want)
        self.assertEqual(requests("flat",1,3,False,True),(3,))
        self.assertEqual(requests("flat",1,4,False,True),())
        self.assertEqual(requests("flat",1,7,False,True),(3,))

    def test_affordable_flat_view_is_only_for_low_calls_and_only_its_group(self):
        self.assertEqual(requests("flat",154,0,False,False),(4,))
        self.assertEqual(requests("flat",154,3,False,False),(3,))
        self.assertEqual(requests("flat",155,0,False,False),(3,))
        self.assertEqual(requests("split",155,8,False,False),(0,))
        self.assertEqual(requests("split",155,8,True,False),(0,1))
