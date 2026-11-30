import unittest
import numpy as np
from harpq.page_clamp import PageClamp, pack_bands, verify_applied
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

    def test_audit_counts_set_changes_not_just_rank_and_detects_false_phase(self):
        natural=self.table.copy();natural[15,0,0]=68;natural[16,0,:2]=[1,0]
        chosen=natural.copy();chosen[:16]=self.table[:16]
        r=verify_applied('prefill',self.table,natural,micro_pages(chosen))
        self.assertEqual(r['prefill'],dict(natural_sets=1,natural_ranks=1,applied_sets=0,applied_ranks=0))
        self.assertEqual(r['decode'],dict(natural_sets=0,natural_ranks=1,applied_sets=0,applied_ranks=1))
        with self.assertRaises(ValueError):verify_applied('decode',self.table,natural,micro_pages(chosen))
