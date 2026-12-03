"""Test the external join and promotion gate without requiring the private WSL workers."""
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harpq import lane_replication, reclaim_trial
from harpq.integrity import sha256_file


class ExternalJoinTest(unittest.TestCase):
    def test_new_scope_pairing_resource_veto_and_no_external_without_both_internal_wins(self):
        # Use the real compare() and executable auditor; stand in only for the
        # private, independently validated process receipts and launch helpers.
        collision=over=False
        def load(p):return json.loads(p.read_bytes())
        def cell(p,mode,b):
            rows=lane_replication.panel_rows(b)
            return dict(scope=p.name,board=2538,host={'peak':1024},data={r:(9,[9]*8) for r in rows},
                        bills={r:[16,1] for r in rows},pins={})
        def native(p,row,fr):
            return dict(scope='a0' if row==40 and collision else p.name,board=2370,host=1024,
                        within=not (row==47 and over),data={row:(10,[10]*8)},guest=[],pins={})
        deps=dict(audit_ram_exchange=SimpleNamespace(load=load,GPU='test',PARENT='test'),
                  audit_group_lookahead=SimpleNamespace(cell=cell,clock=None),
                  budget_scope=SimpleNamespace(cold_private=None),
                  lane_replication=lane_replication,reclaim_trial=reclaim_trial)
        source=Path(__file__).resolve().parents[1]/'scripts/external_group_lookahead.py'
        with patch.dict(sys.modules,deps), TemporaryDirectory() as temp:
            a=runpy.run_path(str(source))['audit'];root=Path(temp);ext=root/'external';fr=root/'parent'
            a.__globals__['native']=native
            witness=root/'witness.json';witness.write_text('{}')
            def setup(qualified):
                v={'comparisons':{'inc':{'pass':True},'serial':{'pass':qualified}},'witness':sha256_file(witness)}
                (root/'report.json').write_text(json.dumps(v))
            setup(False)
            with self.assertRaises(AssertionError):a(root,ext,fr)
            setup(True);r=a(root,ext,fr)
            self.assertEqual(len(r['cells']),12);self.assertEqual(r['comparison']['wins'],8)
            self.assertTrue(r['comparison']['pass']);self.assertEqual(r['metrics']['ahead']['board'],2538)
            self.assertEqual(r['metrics']['q4']['board'],2370)
            def proof_cell(p,mode,b):
                self.assertEqual(mode,'early');return cell(p,mode,b)
            with patch.dict(sys.modules,audit_middle_proof=SimpleNamespace(clock=None,cell=proof_cell)):
                with self.assertRaises(KeyError):a(root,ext,fr,middle=True)
                v=load(root/'report.json');v['comparisons']['base']=v['comparisons'].pop('inc')
                fault=root/'faults.json';fault.write_text('{}');v['faults']=sha256_file(fault)
                (root/'report.json').write_text(json.dumps(v))
                self.assertTrue(a(root,ext,fr,middle=True)['comparison']['pass'])
                with patch.dict(sys.modules,audit_down_loan=SimpleNamespace(clock=None,cell=proof_cell)):
                    self.assertTrue(a(root,ext,fr,loan=True)['comparison']['pass'])
                    with self.assertRaises(ValueError):a(root,ext,fr,middle=True,loan=True)
                with patch.dict(sys.modules,audit_rolling_ticket=SimpleNamespace(clock=None,cell=proof_cell)):
                    with self.assertRaises(ValueError):a(root,ext,fr,wave=True,loan=True)
                    with self.assertRaises(FileNotFoundError):a(root,ext,fr,wave=True)
                    for name in a.__globals__['ORDER']:
                        p=ext/name;p.mkdir(parents=True)
                        (p/'allocator.json').write_text(json.dumps({'MALLOC_MMAP_THRESHOLD_':'131072','MALLOC_TRIM_THRESHOLD_':'131072'}))
                    self.assertTrue(a(root,ext,fr,wave=True)['comparison']['pass'])
                    (ext/'q47/allocator.json').write_text('{}')
                    with self.assertRaises(AssertionError):a(root,ext,fr,wave=True)
                    with patch.dict(sys.modules,default_ticket_panel=SimpleNamespace(clock=None,cell=proof_cell)):
                        with self.assertRaises(AssertionError):a(root,ext,fr,wave='default')
                        for key in a.__globals__['ORDER']:
                            (ext/key/'allocator.json').write_text(json.dumps(dict.fromkeys(
                                ['MALLOC_MMAP_THRESHOLD_','MALLOC_TRIM_THRESHOLD_','MALLOC_ARENA_MAX','GLIBC_TUNABLES'])))
                        self.assertTrue(a(root,ext,fr,wave='default')['comparison']['pass'])
                        with patch.dict(sys.modules,cold_loan_panel=SimpleNamespace(cell=proof_cell)):
                            with self.assertRaises(AssertionError):a(root,ext,fr,wave='cold')
                            witness.write_text('{"qualifies":true}')
                            v['witness']=sha256_file(witness);(root/'report.json').write_text(json.dumps(v))
                            self.assertTrue(a(root,ext,fr,wave='cold')['comparison']['pass'])
                            self.assertEqual(a.__globals__['config'](False,wave='cold')[-1],'run_cold_loan.py')
                        with self.assertRaises(ValueError):a(root,ext,fr,wave='typo')
                setup(True)
            over=True
            self.assertFalse(a(root,ext,fr)['comparison']['pass'])
            collision=True
            with self.assertRaises(AssertionError):a(root,ext,fr)
