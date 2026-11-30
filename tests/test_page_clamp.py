import unittest
import numpy as np
from harpq.page_clamp import PageClamp, pack_bands
from harpq.qlayer import micro_pages


class PageClampTests(unittest.TestCase):
    def setUp(self):
        self.table=np.broadcast_to(np.arange(59,dtype='<u2'),(64,32,59)).copy()
        self.proposal=np.arange(1,60,dtype='<u2')

    def test_strip_only_aligned_complete_bands(self):
        pages=micro_pages(self.table)
        np.testing.assert_array_equal(pack_bands(pages),self.table)
        pages[3,4,5]+=1
        with self.assertRaises(ValueError):pack_bands(pages)

    def test_phase_boundary_does_not_peek_at_other_phase(self):
        for arm,expected in [('all',(True,True)),('prefill',(True,False)),('decode',(False,True))]:
            c=PageClamp(self.table,arm)
            for t,frozen in zip((15,16),expected):
                observed=c.choose(t,31,self.proposal)
                np.testing.assert_array_equal(observed,self.table[t,31] if frozen else self.proposal)
                np.testing.assert_array_equal(c.natural[t,31],self.proposal)
            with self.assertRaises(ValueError):c.choose(15,31,self.proposal)
            with self.assertRaises(ValueError):c.finish()

    def test_reject_duplicate_bands_and_invalid_coordinates(self):
        with self.assertRaises(ValueError):PageClamp(self.table,'fast')
        c=PageClamp(self.table,'all')
        for t,i in ((-1,0),(64,0),(1,32)):
            with self.assertRaises(ValueError):c.choose(t,i,self.proposal)
        self.table[0,0,0]=1
        with self.assertRaises(ValueError):PageClamp(self.table,'all')
