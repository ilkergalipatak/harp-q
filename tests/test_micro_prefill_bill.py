import unittest
import numpy as np
from harpq.micro_prefill import prefill_bill


class PrefillBillTests(unittest.TestCase):
    def test_prefill_reconstructs_each_positions_queue_from_actual_layer_order(self):
        from harpq.micro_prefill import position_queue
        trace=[[layer,j] for layer in range(3) for j in range(4)]
        self.assertEqual(position_queue(trace,3,4,2),[[0,2],[1,2],[2,2]])
        with self.assertRaises(ValueError):position_queue(trace[:-1],3,4,2)
        with self.assertRaises(ValueError):position_queue(trace[::-1],3,4,2)

    def test_deduplicates_per_layer_never_across_layers_and_charges_every_row(self):
        pages=np.array([[[1,2],[2,3]],[[2,3],[2,3]]],dtype=np.uint16)
        b=prefill_bill(pages,[[100,80],[60,50]],row=8,page=4)
        self.assertEqual(b["serial_file_h2d"],[208,178])
        self.assertEqual(b["once_per_layer_file_h2d"],[148,128])
        self.assertEqual(b["also_union_file_h2d"],[136,116])
        self.assertEqual(b["peak_union_pages"],3)

    def test_rejects_changed_geometry_or_invalid_page_ids(self):
        for p in (np.array([[[1,1]]]),np.array([[[-1,2]]]),np.array([[[0,3584]]])):
            with self.assertRaises(ValueError):prefill_bill(p,[[1,1]])
        with self.assertRaises(ValueError):prefill_bill(np.zeros((2,1,1),dtype=int),[[1,1]])
