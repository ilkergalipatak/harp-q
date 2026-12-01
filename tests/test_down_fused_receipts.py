import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_down_cell_fused import pair_layers


class OperatorReceipt(unittest.TestCase):
    def test_different_output_digest_or_wrong_bill_cannot_pass(self):
        bills = [[1, 15728640, 15597568], [2, 30539776, 30277632],
                 [3, 45350912, 44957696], [4, 60162048, 59637760]]
        direct = {f'model.layers.{i}.mlp.down_proj': {'prefixes': bills} for i in (0, 1)}
        layers = {n: [dict(used=d, read=r, h2d=h, outputs={
            k: dict(sha=('a' if k == '1' else 'b')*64, max_abs=0., max_row_rel=0.)
            for k in ('1', '4')}) for d, r, h in bills] for n in direct}
        self.assertEqual(pair_layers(layers, layers, direct)['unique_cases'], 16)
        n = next(iter(layers))
        other = copy.deepcopy(layers)
        other[n][1]['outputs']['1']['sha'] = 'c'*64
        with self.assertRaises(ValueError):
            pair_layers(layers, other, direct)
        other[n][1]['h2d'] += 4096
        with self.assertRaises(ValueError):
            pair_layers(other, other, direct)
