import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from harpq.integrity import sha256_file
from harpq.repaired_envelope import auth32_cases, auth32_name

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_dense_cache_floor import report


class FloorReportTests(unittest.TestCase):
    def test_only_generation_passes_count_and_bound_raw_inputs_cannot_change(self):
        with TemporaryDirectory() as td:
            b = Path(td)
            def put(path,obj):
                path.write_text(json.dumps(obj))
                return sha256_file(path)
            rows = {}
            size = 3 << 20
            cold = dict(ssd_logical=size,ssd_physical=size,weight_h2d=size,
                        requests=4,gpu_hits=0,ram_hits=0)
            warm = dict(cold,ssd_logical=1<<20,ssd_physical=(1<<20)+4096,weight_h2d=2<<20)
            for case in auth32_cases():
                d = b/auth32_name(*case); d.mkdir()
                native = dict(steps=[cold,warm,warm],
                              read_steps=[dict(prefix=2,phase=k,columns=c) for k,c in
                                          [('prompt',8),('prompt',8),('decode',1)]])
                rows[d.name] = dict(native=put(d/'native.json',native),
                                    scope=put(d/'scope.json',{'cache_mib':[1,1]}))
            exp = b/'measured'; h = put(exp,{'rows':rows})
            r = report(b,exp,h)
            self.assertEqual(len(r['profiles']),1)
            self.assertEqual(r['profiles'][0]['forwards'],12)
            self.assertEqual(r['profiles'][0]['aligned_headroom'],4096)
            (d/'scope.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'changed evidence'):report(b,exp,h)
            rows.pop(d.name)
            with self.assertRaisesRegex(ValueError,'all twelve'):report(b,exp,put(exp,{'rows':rows}))
