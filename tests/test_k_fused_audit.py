import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class RouteAudit(unittest.TestCase):
    def test_long_series_refuses_missing_primary_gate(self):
        from launch_k_cache import long_jobs
        gate = dict(warm_io_exact=True, timing_signal=True, cases={str(i):{} for i in range(16)})
        self.assertEqual(list(long_jobs(gate)), [(4,"dense"), (2,"fused"), (4,"fused")])
        for field in ("warm_io_exact","timing_signal","cases"):
            with self.assertRaises(ValueError):
                long_jobs({**gate,field:False})

    def test_fused_claim_requires_same_traffic_no_dense_matrix_and_correct_streamed_history(self):
        from audit_k_fused import validate_step
        names = ['one', 'two']
        s = dict(input=19, token=25, kv=400, count=1, sources=['disk','gpu'],
                 occupied=[640,128], traffic=[['one',2,4096,128],['two',3,0,0]],
                 scope=dict(dense=[],fused=names,kernel='abc'), ns=10, io=[0,4096])
        ref = copy.deepcopy(s)
        self.assertEqual(validate_step(s,ref,'fused',False,'abc'), [4096,128,0])
        for key,value in [('dense',names),('fused',names[::-1]),('kernel','other')]:
            bad=copy.deepcopy(s);bad['scope'][key]=value
            with self.assertRaises(ValueError): validate_step(bad,ref,'fused',False,'abc')
        for key,value in [('sources',['ram','gpu']),('count',16),('io',[0,0]),('occupied',[0,0])]:
            bad=copy.deepcopy(s);bad[key]=value
            with self.assertRaises(ValueError): validate_step(bad,ref,'fused',False,'abc')
