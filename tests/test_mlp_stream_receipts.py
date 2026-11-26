import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mlp_stream_pilot import check_calls, compare_packets
from harpq.mistral_spec import PROJECTIONS


class StreamReceiptTests(unittest.TestCase):
    def test_equal_precision_counts_cannot_hide_swapped_matrices(self):
        calls=[[f'model.layers.{i}.{name}',{'mlp.gate_proj':2,'mlp.down_proj':4}.get(name,3)]
               for i in range(32) for name in PROJECTIONS]
        self.assertEqual(check_calls(calls,4,'down',1),{2:32,3:160,4:32})
        calls[4][1],calls[6][1]=calls[6][1],calls[4][1]
        with self.assertRaises(ValueError):check_calls(calls,4,'down',1)
        with self.assertRaises(ValueError):check_calls(calls[:-1],4,'down',1)

    def test_warm_physical_savings_are_not_h2d_savings(self):
        x=dict(ssd_physical=30000000,requests=40000,ssd_logical=22000000,weight_h2d=80000000)
        y=dict(ssd_physical=19514240,requests=38464,ssd_logical=21969280,weight_h2d=80000128)
        self.assertEqual(compare_packets(x,y,True)['weight_h2d'],-128)
        with self.assertRaises(ValueError):compare_packets(x,y,False)
        with self.assertRaises(ValueError):compare_packets(x,dict(y,requests=39999),True)
