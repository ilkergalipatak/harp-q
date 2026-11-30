import unittest

from harpq.qconfirm import check_placement, placement_replay


class PlacementTests(unittest.TestCase):
    def test_only_full_offload_may_omit_its_legacy_layer_field(self):
        check_placement({},33)
        check_placement({'gpu_layers':14},14)
        for record,layers in (({},14),({'gpu_layers':14},33),({'gpu_layers':33},14),({},12)):
            with self.assertRaises(ValueError):check_placement(record,layers)

    def test_stderr_must_confirm_the_actual_requested_layer_count(self):
        check_placement({'gpu_layers':14},14,'llama_model_load: offloaded 14/33 layers to GPU\n')
        for log in ('', 'offloaded 33/33 layers to GPU', 'offloaded 114/33 layers to GPU'):
            with self.assertRaises(ValueError):check_placement({'gpu_layers':14},14,log)

    def test_replacing_external_does_not_refit_or_hide_a_failed_margin(self):
        import math
        orig={k:[3.0]*512 for k in ('micro','staticmicro','dynamic472','external')}
        orig['staticmicro']=[3.1]*512
        result=placement_replay(orig,[2.95]*512)
        self.assertFalse(result['pass_all'])
        self.assertAlmostEqual(result['primary']['external']['upper_pct'],100*math.expm1(.05))
        self.assertEqual(orig['external'],[3.0]*512)
        with self.assertRaises(ValueError):placement_replay(orig,[2.95]*511)
