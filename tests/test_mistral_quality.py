import unittest
import numpy as np
from harpq.mistral_quality import select_windows, token_losses


class MistralQualityTests(unittest.TestCase):
    def test_disjoint_teacher_forcing_windows_include_first_and_last_token(self):
        starts, windows = select_windows(np.arange(1200))
        self.assertEqual((starts[0], starts[-1]), (0, 1071))
        self.assertEqual(windows.shape, (8, 129))
        self.assertTrue(all(b-a >= 129 for a,b in zip(starts,starts[1:])))
        self.assertEqual(len(set(windows.ravel())), 8*129)
        with self.assertRaises(ValueError): select_windows(np.arange(1031))

    def test_stable_nll_and_exact_target_alignment(self):
        logits = np.array([[[9000,9000],[0,np.log(3)]]],dtype='f4')
        labels = np.array([[0,1]])
        np.testing.assert_allclose(token_losses(logits,labels), [[np.log(2),np.log(4/3)]])
        for wrong in (np.array([[0,-1]]), labels.T, np.array([[1.,0.]])):
            with self.assertRaises(ValueError): token_losses(logits,wrong)
        logits[0,0,0]=np.nan
        with self.assertRaises(ValueError): token_losses(logits,labels)
