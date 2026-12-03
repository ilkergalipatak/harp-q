import unittest


class ResourceRequestTest(unittest.TestCase):
    def test_resource_challenge_requires_external_pass_bound_to_the_same_internal_report(self):
        import json,runpy,sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from types import SimpleNamespace
        from unittest.mock import patch
        from harpq.integrity import sha256_file as H
        from harpq import reclaim_trial
        deps=dict(audit_down_loan=SimpleNamespace(H=H,load=lambda p:json.loads(p.read_bytes())),
                  audit_ram_exchange=SimpleNamespace(GPU='test'),budget_scope=SimpleNamespace(cold_private=None),
                  reclaim_trial=reclaim_trial)
        with TemporaryDirectory() as temp,patch.dict(sys.modules,deps):
            gate=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/admit_cold_native15.py'))['gate']
            root=Path(temp);(root/'external').mkdir()
            path=root/'report.json';ext=root/'external/report.json'
            path.write_text(json.dumps(dict(comparisons={k:{'pass':True} for k in ('base','serial')})))
            for good_parent,good_external in ((False,True),(True,False),(True,True)):
                ext.write_text(json.dumps(dict(parent=H(path) if good_parent else 'wrong',comparison={'pass':good_external})))
                if good_parent and good_external:gate(root)
                else:
                    with self.assertRaises(AssertionError):gate(root)

    def test_resource_probe_is_not_a_primary_timing_row_and_cannot_replace_control(self):
        from harpq.native_resource_request import placement
        self.assertEqual(placement(0,4,True,False,True),15)
        self.assertEqual(placement(0,40,True,True,False),14)
        self.assertEqual(placement(1,2,False,False,False),14)
        for args in ((0,40,True,True,True),(0,4,False,False,True),(1,4,True,False,True),
                     (0,4,True,True,True),(0,4,True,False,False)):
            with self.assertRaises(ValueError):placement(*args)
