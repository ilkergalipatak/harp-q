import unittest
from harpq.two_endpoint_union import members, wanted


class TwoEndpointUnion(unittest.TestCase):
    def test_low_frame_and_missing_upgrade_dependencies(self):
        self.assertEqual(members(0),((0,1),(2,)))
        self.assertEqual(members(14),((0,),(1,)))
        self.assertEqual(wanted(0,True,False),(0,1))
        self.assertEqual(wanted(0,True,True),(0,))
        self.assertEqual(wanted(0,False,True),(0,))
        self.assertEqual(wanted(14,False,False),(0,))
        with self.assertRaises(ValueError): wanted(14,True,True)
        with self.assertRaises(ValueError): members(448)
