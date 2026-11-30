from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from harpq.anchor_packets import decode_stripe, encode_stripe
from harpq.marian_bands import StageBands, dense_levels, pack_fc2, strongest
from harpq.marian_audit import audit_reads, local_projection, sentence_nll


class MarianBandTests(unittest.TestCase):
    def test_local_oracle_uses_input_columns_and_the_correct_token(self):
        w4 = np.ones((2, 8), dtype="f4")
        w6 = w4 + np.arange(8, dtype="f4")
        x = np.array([[4,0,0,0,0,0,0,1], [1,0,0,0,0,0,0,4]], dtype="f4")
        out = local_projection(x, w4, w6, [0,7], [0,1])
        np.testing.assert_array_equal(out, [[5,6],[33,34]])

    def test_audit_rejects_equal_bytes_from_wrong_band_or_layer(self):
        rows = [[[4, 4, [[4*40960, 40960, 32768]]]] for _ in range(6)]
        self.assertEqual(audit_reads("dynamic", rows, 1, [0]*6), (245760, 196608))
        rows[0][0][2][0][0] = 0
        with self.assertRaises(ValueError):
            audit_reads("dynamic", rows, 1, [0]*6)
        with self.assertRaises(ValueError):
            audit_reads("dynamic", rows[1:], 1, [0]*6)

    def test_sentence_nll_weights_targets_and_does_not_overflow(self):
        z = np.array([[1000,1000],[0,0],[0,1]], dtype="f4")
        losses = sentence_nll(z, [0,1,1], [1,3])
        np.testing.assert_allclose(losses, [np.log(2), (np.log(2)+np.log1p(np.exp(-1)))/2])
        with self.assertRaises(ValueError):
            sentence_nll(z, [0,1,1], [1,2])

    def test_score_uses_current_squared_energy_and_breaks_ties_by_lowest_id(self):
        x = np.zeros(2048, dtype="f4")
        x[511], x[768] = -8, 8
        self.assertEqual(strongest(x), 1)
        x[770] = 1
        self.assertEqual(strongest(x), 3)
        with self.assertRaises(ValueError):
            strongest(np.zeros((2, 2048)))

    def test_separate_oracle_all_prefixes_and_only_selected_frames(self):
        w = np.random.default_rng(51).normal(size=(512, 2048)).astype("f4")
        gold = dense_levels(w)
        for i in range(4):
            np.testing.assert_array_equal(gold[i][:, :128].T,
                decode_stripe(encode_stripe(w[:, :128].T)[:i+1], 512))
        with TemporaryDirectory() as d:
            root = Path(d)
            index = pack_fc2(root, 2, w)
            reader = StageBands(root, 2, index, direct=False)
            np.testing.assert_array_equal(reader.base.T, gold[1])
            for band in (7, 0, 3):
                payload, offsets = reader.fetch(band)
                self.assertEqual(offsets, [(band*40960, 40960)])
                self.assertEqual(len(payload), 32768)
                digits = np.unpackbits(np.frombuffer(payload, "u1"), bitorder="little").reshape(-1, 2)
                signed = ((digits[:, 0].astype("i1") + 2*digits[:, 1].astype("i1") + 2) % 4 - 2)
                sl = slice(band*256, (band+1)*256)
                refined = reader.base[sl] + reader.signed_scale[sl]*signed.reshape(256,512)*0.25
                np.testing.assert_array_equal(refined.T, gold[2][:, sl])
            path = root/"fc2_2.2"
            with path.open("r+b") as f:
                f.seek(7*40960); f.write(b"X")
            self.assertEqual(len(reader.fetch(0)[0]), 32768)
            with self.assertRaises(ValueError):
                reader.fetch(7)
            path.unlink()
            self.assertEqual(reader.fetch(2), (None, []))
            np.testing.assert_array_equal(reader.base.T, gold[1])
