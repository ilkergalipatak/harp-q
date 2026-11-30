import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class LayerBudgetTests(unittest.TestCase):
    def test_closest_suffix_uses_real_byte_sizes_not_mean_layer_or_capacity(self):
        from k_layer_budget import nearest
        self.assertEqual(nearest([150,90,15,15],55),(2,30))
        self.assertEqual(nearest([100,100,100],150),(1,100))
        self.assertEqual(nearest([90,30],120),(2,120))
        for sizes,b in (([],10),([0,5],5),([50],0),([True],2)):
            with self.assertRaises(ValueError):nearest(sizes,b)

    def test_layout_check_cannot_count_gpu_norm_buffers_as_decoder_payload(self):
        from k_layer_budget import verify_assignment
        lines=["load_tensors: layer %3d assigned to device %s, is_swa = 0"%
               (i,"CUDA0" if 22<=i<32 else "CPU") for i in range(33)]
        lines+=["load_tensors: offloaded 10/33 layers to GPU"]
        verify_assignment("\n".join(lines),10)
        for bad in (lines[:-1],lines+lines[:1],lines[:22]+[lines[22].replace("CUDA0","CPU")]+lines[23:]):
            with self.assertRaises(ValueError):verify_assignment("\n".join(bad),10)
