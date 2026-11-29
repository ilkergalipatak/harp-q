import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_mixtral_e6_holdout import audit, digest
from harpq.mixtral_e6_holdout import summary


class E6Audit(unittest.TestCase):
    def test_rejects_unsealed_panel_and_reports_pairing(self):
        with TemporaryDirectory() as d:
            root=Path(d); panel=root/'panel'; panel.mkdir()
            np.save(panel/'ids.npy',np.ones((24,38),dtype=np.int64))
            (panel/'seal.json').write_text(json.dumps(dict(ids=digest(panel/'ids.npy'),starts=list(range(24)))))
            seal=digest(panel/'seal.json')
            rows=[dict(window=w,pos=p,token=1,bf0=[6,4],q0=[6,4],bf1=[2,1],q1=[2,0],patched=[2,1])
                  for w in range(24) for p in range(6,38)]
            outcome=summary(rows)
            result=dict(panel=seal,rows={},results={})
            for arm in ('trace33','trace32'):
                f=root/(arm+'.json'); f.write_text(json.dumps(rows))
                result['rows'][arm]=digest(f);result['results'][arm]=outcome
            (root/'result.json').write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                audit(root,panel)
            checked=audit(root,panel,expected_seal=seal)
            self.assertEqual(checked['trace33']['improved_windows'],24)
            self.assertEqual(checked['paired_net_mixed_minus_sustained']['ci'],[0.,0.])
