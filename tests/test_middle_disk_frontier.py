import unittest
from harpq.middle_disk_frontier import flat_views


class DiskFrontier(unittest.TestCase):
    def test_extra_catalog_page_must_fit_and_be_read_nine_times(self):
        # With 63 old records the next entry crosses the 4KiB page boundary.
        views=[(2,4096,12288),(5,4096,16384)]
        self.assertEqual(flat_views(63,4096,views),(0,0,[]))
        self.assertEqual(flat_views(63,8192,views),(5*16384-9*4096,8192,[5]))

    def test_cheapest_view_is_not_necessarily_the_best(self):
        self.assertEqual(flat_views(4,3,[(0,2,6),(1,3,10)]),(50,3,[1]))
