import unittest
import tempfile
import importlib.util
from hashlib import sha256
from pathlib import Path
import numpy as np

from harpq.anchor_packets import encode_stripe, decode_stripe, frame, read_matrix
from harpq.integrity import crc32c
from harpq.mistral_gate_scale import encode, decision


class GateScale(unittest.TestCase):
    def test_strict_w4_fit_at_same_budget(self):
        rng = np.random.default_rng(90)
        w = rng.normal(size=(128, 256)).astype('f4')
        w[0] = 0
        old, new = encode_stripe(w), encode(w)
        self.assertEqual(list(map(len, old)), list(map(len, new)))
        self.assertEqual(encode(w), new)
        for d in range(1, 5):
            self.assertTrue(np.isfinite(decode_stripe(new[:d], 256)).all())
        def errors(parts):
            return ((decode_stripe(parts[:2], 256).astype('f8')-w)**2).reshape(-1,128).sum(1)
        self.assertTrue((errors(new) <= errors(old)).all())
        self.assertLess(errors(new).sum(), errors(old).sum())
        zeros = np.zeros_like(w)
        self.assertEqual(encode(zeros), encode_stripe(zeros))
        # Exact codes must not change even when a candidate scale ties.
        exact = np.tile(np.arange(128) % 8, (128,2)).astype('f4')
        self.assertEqual(encode(exact), encode_stripe(exact))
        for bad in (w[:1], w[:, :129], w*np.nan):
            with self.assertRaises(ValueError): encode(bad)

    def test_paired_decision(self):
        x = np.ones((64,64))
        self.assertFalse(decision(x,x)['pass'])
        self.assertTrue(decision(x*.9,x)['pass'])
        bad=x*.9;bad[:,:16]=2
        self.assertFalse(decision(bad,x)['pass'])
        for a in (x[:32], x*np.nan, -x):
            with self.assertRaises(ValueError): decision(a,x)

    def test_all_gate_reads_are_billed_once_at_w4(self):
        from harpq.mistral_gate_scale import GATES, check_gate_reads
        m={n:dict(size=[12,8,8,8],shape=[14336,4096]) for n in GATES}
        bill={n:20 for n in GATES}
        self.assertEqual(check_gate_reads(m,bill),640)
        for invalid in ({}, {**bill, next(iter(GATES)):28}, {**bill,'other':0}):
            with self.assertRaises(ValueError): check_gate_reads(m,invalid)

    def test_replay_rejects_partial_ledger_before_opening_data(self):
        path=Path(__file__).resolve().parents[1]/'scripts'/'audit_mistral_gate_scale.py'
        spec=importlib.util.spec_from_file_location('gate_auditor',path)
        mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'receipts.sha256').write_text('0  control/result.json\n')
            with self.assertRaisesRegex(ValueError,'evidence mismatch'):
                mod.audit(root,None,None,None)

    def test_physical_inventory_and_hole(self):
        from harpq.mistral_gate_scale import physical_requests, expected_opens
        req=physical_requests()
        self.assertEqual(len(req),40)
        self.assertEqual(req[:32],[(i,2,False) for i in range(32)])
        self.assertEqual([i for i,d,h in req if h],[0,31])
        self.assertEqual(expected_opens(4,True),[0,1])
        self.assertEqual(expected_opens(4,False),[0,1,2,3])
        for d,h in ((0,False),(3,True)):
            with self.assertRaises(ValueError):expected_opens(d,h)

    def test_sealed_stage_files_and_missing_leaf(self):
        from harpq.mistral_gate_scale import pack_matrix
        w=np.random.default_rng(7).normal(size=(128,128)).astype('f4')
        n='model.layers.0.mlp.gate_proj'
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); dest=root/'fit';dest.mkdir()
            h=bytes(32);meta=dict(shape=[128,128],size=[],sha=[])
            for i,body in enumerate(encode_stripe(w)):
                blob=frame(n,0,128,i,h,body)
                (root/f'{n}.{i}').write_bytes(blob);h=sha256(blob).digest()
                meta['size'].append(len(blob));meta['sha'].append(h.hex())
            new,stats=pack_matrix(n,root,meta,lambda row:w,dest,crc32c)
            self.assertEqual(meta['size'],new['size'])
            self.assertEqual(stats['weights'],w.size)
            self.assertLess(stats['candidate_sse'][1],stats['original_sse'][1])
            (_,parts,_),=list(read_matrix(dest,n,new,4))
            self.assertEqual(parts,encode(w))
            (dest/f'{n}.3').unlink()
            (_,parts,_),=list(read_matrix(dest,n,new,4))
            self.assertEqual(parts,encode(w)[:3])
            other=root/'wrong';other.mkdir()
            with self.assertRaises(ValueError):
                pack_matrix(n,root,meta,lambda row:-w,other,crc32c)
