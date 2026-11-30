import unittest
import numpy as np

from harpq.qlayer import allocation, band_starts, layer_order, verdict, micro_choices


class LayerBandTests(unittest.TestCase):
    def test_train_ties_and_budget(self):
        base=np.ones(32); probe=np.ones((32,32));probe[31]=.9
        order=layer_order(base,probe)
        self.assertEqual(order,[31,*range(31)])
        for arm,total,max_ranges in (("focus",5,5),("spread",32,59)):
            sizes=allocation(order,arm)
            self.assertEqual(sum(sizes),15104)
            self.assertEqual(sum(s>0 for s in sizes),total)
            self.assertEqual(sum((s//256 if arm=="spread" else 1) for s in sizes if s),max_ranges)
        with self.assertRaises(ValueError): allocation([0]*32,"focus")
        with self.assertRaises(ValueError): layer_order(base,probe*np.nan)

    def test_contiguous_band_ranking(self):
        energy=np.zeros((3,14));energy[0,10:13]=2;energy[1,13]=5
        np.testing.assert_array_equal(band_starts(energy,768),[[2560],[2816],[0]])
        np.testing.assert_array_equal(band_starts(energy,512),[[2560,2816],[3328,0],[0,256]])
        with self.assertRaises(ValueError):band_starts(energy,472)

    def test_screen_is_paired_and_needs_static_win(self):
        base=np.ones(64)
        self.assertTrue(verdict(base,base+.01,base)["advance"])
        self.assertFalse(verdict(base,base,base)["advance"])
        self.assertFalse(verdict(base+.01,base+.02,base)["advance"])

    def test_micro_groups_preserve_layer_budget(self):
        scores=np.zeros((2,448));scores[1,::2]=1
        selected,reads=micro_choices(scores)
        self.assertEqual(selected.shape,(2,59))
        np.testing.assert_array_equal(selected[0],np.arange(59))
        np.testing.assert_array_equal(selected[1],2*np.arange(59))
        np.testing.assert_array_equal(reads,[1,59])
        with self.assertRaises(ValueError):micro_choices(np.ones(447))

    def test_packed_micro_pages_in_gate_rank_order(self):
        from harpq.qlayer import micro_pages
        bands=np.arange(59)[::-1]
        pages=micro_pages(bands)
        np.testing.assert_array_equal(pages[:8],np.arange(464,472))
        np.testing.assert_array_equal(np.sort(pages),np.arange(472))
        with self.assertRaises(ValueError):micro_pages(np.repeat(1,59))
