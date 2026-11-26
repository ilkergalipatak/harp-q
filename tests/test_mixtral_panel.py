import unittest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mixtral_panel_inputs import select_ids


class MixtralPanelTests(unittest.TestCase):
    def test_per_case_trace_rejects_swapped_requests_even_if_aggregate_bytes_equal(self):
        from types import SimpleNamespace
        from audit_mixtral_panel import panel_trace
        from audit_mixtral_traffic import verify_trace
        from harpq.checkpoint_block import ATTN,expert_names
        names=[*ATTN,*(n for e in range(8) for n in expert_names(e))]
        layouts={n:SimpleNamespace(chunk_count=1) for n in names}
        packets={(n,s,0):('harpq_extent',1,i+3,0,4096)
                 for i,n in enumerate(names) for s in range(4)}
        routes=[[[i%8,(i+1)%8]]*4 for i in range(16)]
        def plan(rs):return panel_trace(2,rs,layouts,packets)
        observations=[' '.join(map(str,row)) for row in plan(routes)]
        verify_trace(observations,plan(routes))
        swapped=routes.copy();swapped[:2]=swapped[:2][::-1]
        with self.assertRaises(ValueError):verify_trace(observations,plan(swapped))
        with self.assertRaises(ValueError):list(plan(routes[:-1]))
        with self.assertRaises(ValueError):verify_trace(observations[1:],plan(routes))

    def test_slices_are_disjoint_fixed_before_routing_and_preserve_source_order(self):
        source=np.arange(8*129,dtype='<i8').reshape(8,129)
        out=select_ids(source)
        self.assertEqual(out.shape,(16,4))
        np.testing.assert_array_equal(out[0],source[0,16:20])
        np.testing.assert_array_equal(out[1],source[0,80:84])
        np.testing.assert_array_equal(out[15],source[7,80:84])
        np.testing.assert_array_equal(out,select_ids(source))
        for bad in (source.astype('f4'),source[:-1],np.zeros_like(source),source+32000):
            with self.assertRaises(ValueError):select_ids(bad)
