import unittest
import numpy as np
from harpq.marian_choice import choices,reduce


class MarianChoice(unittest.TestCase):
    def test_cross_terms_in_true_error_not_energy_times_error(self):
        x=np.array([[1.,1.],[2.,1.]])
        w=np.array([[1.],[-1.]])
        en,cost=choices(x,w,np.zeros_like(w),np.zeros_like(w),2)
        np.testing.assert_array_equal(en,[[1,1],[4,1]])
        np.testing.assert_array_equal(cost,[[1,1],[1,4]])

    def test_every_sentence_and_layer_required(self):
        with self.assertRaises(ValueError):reduce([],[])
