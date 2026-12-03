import unittest
from harpq.middle_seekable import recipe, accesses


class Seekable(unittest.TestCase):
    def test_group_has_two_or_one_self_contained_endpoints(self):
        self.assertEqual(recipe(0,False),((0,1),(2,)))
        self.assertEqual(recipe(14,False),((0,),(1,)))
        self.assertEqual(recipe(14,True),((3,),()))
        self.assertEqual(accesses(False,3,True),(0,1))
        self.assertEqual(accesses(False,4,True),())
        self.assertEqual(accesses(False,7,True),(0,))
        self.assertEqual(accesses(True,7,False),(0,))
