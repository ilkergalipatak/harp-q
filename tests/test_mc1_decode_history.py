import unittest
import numpy as np
from harpq.mc1_decode_history import study_inputs, q4_batches, price_decode


class DecodeHistory(unittest.TestCase):
    def test_all_49_forward_bills_are_required_without_relaxing_free4(self):
        from harpq.down_generation import verify_calls
        from harpq.mc1_decode_history import verify_history_calls
        call=[[i,4 if i in (1,24,29,30) else 3] for i in range(32)]
        self.assertEqual(verify_history_calls(call*49),1568)
        for bad in [call*48,(call*49)[:-1],call*48+call[::-1]]:
            with self.assertRaises(ValueError):verify_history_calls(bad)
        with self.assertRaises(ValueError):verify_calls(call*49,49)

    def test_neither_engine_gets_last_label(self):
        ids=np.arange(65,dtype='i8')
        self.assertEqual(study_inputs(ids),list(range(64)))
        self.assertEqual(q4_batches(ids),[list(range(16))]+[[i] for i in range(16,64)])
        for bad in (ids[:-1],ids.astype(float),ids-1):
            with self.assertRaises(ValueError):study_inputs(bad)

    def test_one_slot_never_reuses_previous_layers_bundle_at_decode(self):
        c=np.tile(np.arange(472,dtype='u2'),(32,1))
        r=price_decode(c,[100,200])
        self.assertEqual(r,dict(file_h2d=[100,200],hits=0,misses=32,read_requests=32))
        c[:,-1]=800
        self.assertEqual(price_decode(c,[100,200])['read_requests'],64)
        c[:,0]=1
        with self.assertRaises(ValueError):price_decode(c,[100,200])
