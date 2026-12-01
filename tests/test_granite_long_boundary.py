import sys
import unittest
from unittest.mock import patch
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from granite_long_boundary import boundary,route_differences


class LongBoundaryTest(unittest.TestCase):
    def test_model_construction_as_well_as_hooks_runs_in_inference_mode(self):
        import granite_long_boundary as module
        active=[]
        @contextmanager
        def context():
            active.append(1)
            try:yield
            finally:active.pop()
        with patch.dict(sys.modules,torch=SimpleNamespace(inference_mode=context)), \
             patch.object(module,"_capture",side_effect=lambda *_:bool(active),create=True):
            self.assertTrue(module.capture(None,None))
        self.assertEqual(active,[])

    def test_separates_order_set_and_earliest_raw_bit(self):
        ref=np.array([[[0,1,2],[0,1,2]],[[0,1,2],[0,1,2]]])
        got=ref.copy();got[0,1]=[1,0,2];got[1,0]=[0,1,3]
        self.assertEqual(route_differences(ref,got),dict(order_only=1,different_set=1,first=[0,1]))
        a=np.zeros((2,2,6,3),dtype='<u2');b=a.copy();b[1,0,2,1]=0x8000
        self.assertIsNone(boundary(a,a))
        self.assertEqual(boundary(a,b),dict(pos=1,layer=0,op="context",channel=1,ref=0,native=32768,channels=1))
