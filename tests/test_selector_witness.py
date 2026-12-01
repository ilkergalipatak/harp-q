import unittest
import numpy as np
from harpq.selector_witness import contrast, describe, selected_sites
from harpq.qlayer import micro_pages


class SelectorWitnessTests(unittest.TestCase):
    def test_down_free4_capture_uses_first_two_positions_of_layer20_only(self):
        from harpq.selector_witness import band_pair
        for width in (16,17,18,19):
            self.assertEqual(selected_sites('mc1-wiki',width),((0,20),(1,20)))
        with self.assertRaises(ValueError):selected_sites('mc1-wiki',20)
        e=np.arange(448,dtype='f8')
        self.assertEqual(band_pair(e,(390,330))['signed_gap'],60.)

    def test_reversal_inside_top59_is_not_a_cutoff_exchange_or_a_tie(self):
        from harpq.selector_witness import band_pair
        e=np.zeros(448);e[:41]=4;e[338]=2;e[390]=3
        self.assertEqual(band_pair(e),dict(energy=[2.,3.],signed_gap=-1.,ranks=[42,41]))
        e[338]=3
        self.assertEqual(band_pair(e)['ranks'],[41,42])
        with self.assertRaises(ValueError):band_pair(e[:400])

    def test_rolling_capture_uses_absolute_coordinates_not_local_decode_row(self):
        from harpq.selector_witness import rows_in_call
        sites=selected_sites('free-play',31)
        self.assertEqual(sites,((28,28),(29,28)))
        self.assertEqual(rows_in_call(sites,28,0,16),[])
        self.assertEqual(rows_in_call(sites,28,29,1),[(29,0)])
        self.assertEqual(rows_in_call(sites,27,29,1),[])
        self.assertEqual(rows_in_call(selected_sites('wiki',64),3,0,64),[(8,8)])
        with self.assertRaises(ValueError):selected_sites('free-play',64)

    def test_first_disagreement_and_decode_control_are_frozen(self):
        self.assertEqual(selected_sites('wiki',64),((8,3),(19,8)))
        self.assertEqual(selected_sites('wiki',16),((8,3),))
        self.assertEqual(selected_sites('play',64),((8,13),))
        with self.assertRaises(ValueError):selected_sites('other',16)

    def sample(self):
        perm=np.arange(14336)[::-1].astype('i4')
        gate=np.repeat(np.arange(448,0,-1,dtype='f4'),32)[perm]
        energy=(gate[perm].astype('f8')**2).reshape(448,32).sum(-1)
        return gate,perm,energy,np.arange(59),micro_pages(np.arange(59))

    def test_cutoff_is_in_physical_band_order_and_keeps_exact_ties(self):
        g,p,e,b,pages=self.sample()
        g[p[59*32:60*32]]=g[p[58*32]];e[59]=e[58]
        r=describe(g,p,e,b,pages)
        self.assertEqual((r['last'],r['first_out'],r['gap'],r['tied_at_cutoff']),(58,59,0.,2))
        self.assertTrue(r['cpu_order_equal'])

    def test_reject_wrong_ranked_pages_permutation_and_wrong_observed_order(self):
        g,p,e,b,pages=self.sample()
        for args in ((g,p,e,b,pages[::-1]),(g,np.zeros_like(p),e,b,pages),
                     (g,p,e,b[::-1],micro_pages(b[::-1]))):
            with self.assertRaises(ValueError):describe(*args)

    def test_input_change_can_exchange_one_band_without_a_tie(self):
        g,p,e,b,_=self.sample()
        h=g.copy();h[p[59*32:60*32]]+=1.5
        f=(h[p].astype('f8')**2).reshape(448,32).sum(-1)
        c=np.argsort(-f,kind='stable')[:59]
        r=contrast((g,p,e,b),(h,p,f,c))
        self.assertEqual((r['left_only'],r['right_only'],r['changed_channels']),([58],[59],32))
        self.assertEqual(r['exchanges']['59']['ranks_one_based'],[60,59])
        with self.assertRaises(ValueError):contrast((g,p,e,b),(h,p[::-1],f,c))
