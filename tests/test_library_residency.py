import unittest


class ResidencyTest(unittest.TestCase):
    def test_same_resident_total_can_hide_different_pages_and_partial_tail(self):
        from harpq.library_residency import changes
        self.assertEqual(changes(bytes([1,0,1]),bytes([0,1,0]),9000),
                         dict(before=4904,after=4096,gained=4096,lost=4904))
        self.assertEqual(changes(bytes([1]),bytes([1]),4096)['gained'],0)
        for a,b,n in ((b'',b'',0),(b'\0',b'\1',4097),(b'\2',b'\0',1)):
            with self.assertRaises(ValueError):changes(a,b,n)
