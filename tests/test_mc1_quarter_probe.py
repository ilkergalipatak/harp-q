import unittest
import numpy as np
from harpq.qlayer import micro_pages
from harpq.selector_witness import selected_sites


class CutoffProbe(unittest.TestCase):
    def test_only_issued_prompt_and_two_flanking_layers(self):
        self.assertEqual(selected_sites('quarter-play64',16),((8,19),(8,20),(8,21),(8,22)))
        with self.assertRaises(ValueError):selected_sites('quarter-play64',19)

    def test_signed_margin_is_on_same_band_pair_in_both_inputs(self):
        from harpq.mc1_quarter_probe import site_report
        perm=np.arange(14336);z=np.repeat(np.arange(448,0,-1,dtype='f4'),32)
        def observed(g):
            energy=(g.astype('f8')**2).reshape(448,32).sum(1)
            bands=np.argsort(-energy,kind='stable')[:59]
            return (g,perm,energy,bands),micro_pages(bands)
        orig,op=observed(z)
        live=z.copy();live[59*32:60*32]+=2
        changed,cp=observed(live)
        s=site_report(orig,changed,op,cp)
        self.assertEqual(s['kind'],'set')
        self.assertEqual(s['bands_dense_physical'],[58,59])
        self.assertGreater(s['dense_minus_physical_band_energy']['dense'],0)
        self.assertLess(s['dense_minus_physical_band_energy']['physical'],0)
        self.assertEqual(site_report(orig,orig,op,op)['kind'],'identical')
        with self.assertRaises(ValueError):site_report(orig,changed,op,op)
