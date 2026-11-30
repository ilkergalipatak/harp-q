import unittest
import hashlib
import json
import tempfile
from pathlib import Path
import numpy as np
from harpq import k_requests,qconfirm
from harpq.qconfirm import freeze_starts, decision, source_intervals, locked_panel


class ConfirmTests(unittest.TestCase):
    def test_second_source_requires_explicit_digest_and_full_stratified_panel(self):
        starts=[j*361972//32+150*i for j in range(32) for i in range(16)]
        row=dict(source=qconfirm.PLAY,seed=620430,starts=starts,blocked=514,panel="a"*64,
                 first_source_seal=qconfirm.SEAL,requests_seal=k_requests.SEAL,
                 chunks=[hashlib.sha256(bytes([i])).hexdigest() for i in range(8)])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"seal.json"
            def put(obj):
                data=json.dumps(obj).encode();path.write_bytes(data)
                return hashlib.sha256(data).hexdigest()
            pin=put(row)
            self.assertEqual(locked_panel(path,pin),row)
            self.assertEqual(qconfirm.chunk_pin(path,2,pin),row["chunks"][2])
            with self.assertRaises(ValueError): locked_panel(path)
            with self.assertRaises(ValueError): qconfirm.chunk_pin(path,-1,pin)
            for change in (dict(source="different"),dict(seed=620403),dict(blocked=512),
                           dict(starts=starts[16:]+starts[:16]),dict(starts=starts[:-1]),
                           dict(chunks=["b"*64]*8),dict(chunks=["not a digest"]+row["chunks"][1:]),
                           dict(requests_seal="changed"),dict(first_source_seal="absent")):
                pin2=put({**row,**change})
                with self.subTest(change=list(change)),self.assertRaises(ValueError): locked_panel(path,pin2)
                with self.assertRaises(ValueError): locked_panel(path,pin)

    def test_cross_source_blocklist_binds_actual_rows_not_just_offsets(self):
        text=np.arange(300,dtype="<i8")
        starts=[0,235];rows=np.stack([text[:65],text[-65:]])
        self.assertEqual(source_intervals(text,starts,rows),[(0,65),(235,300)])
        for wrong in ([-1,235],[0,236],[0,0],[1,235],[True,235],[0]):
            with self.subTest(wrong=wrong),self.assertRaises(ValueError):
                source_intervals(text,wrong,rows)
        with self.assertRaises(ValueError): source_intervals(text,starts,rows[::-1])
        with self.assertRaises(ValueError): source_intervals(text,starts,rows.astype("f8"))

    def test_guard_and_duplicate_text_and_quota(self):
        corpus=np.arange(16000,dtype="i8")
        corpus[9000:9500]=corpus[500:1000]
        prior=[corpus[500:1000]]
        s=freeze_starts(corpus,[(1500,1720)],prior,4,3,17)
        self.assertEqual(s,freeze_starts(corpus,[(1500,1720)],prior,4,3,17))
        self.assertEqual([sum(j*4000<=v<(j+1)*4000 for v in s) for j in range(4)],[3]*4)
        self.assertTrue(min(np.diff(s))>=129)
        seen={tuple(prior[0][i:i+12]) for i in range(len(prior[0])-11)}
        for v in s:
            self.assertTrue(v+129<=1500 or v>=1784)
            grams={tuple(corpus[i:i+12]) for i in range(v,v+54)}
            self.assertTrue(seen.isdisjoint(grams));seen.update(grams)

    def test_never_substitute_or_reuse_in_impossible_stratum(self):
        with self.assertRaises(ValueError):freeze_starts(np.zeros(1000,"i8"),[],[],2,2,7)

    def test_external_gate_is_not_the_internal_gate(self):
        x=np.ones(512);scores=dict(micro=x,dynamic472=x,staticmicro=x+.1,external=x-.02)
        self.assertFalse(decision(scores)["pass_all"])
        scores["external"]=x.copy()
        self.assertTrue(decision(scores)["pass_all"])
        scores["micro"]=x[:64]
        with self.assertRaises(ValueError):decision(scores)

    def test_spatial_clustering_can_block_promotion(self):
        micro=np.ones(512)
        clustered=np.repeat(np.tile([-.025,.033],16),16)
        result=decision(dict(micro=micro,external=micro-clustered,staticmicro=micro+.02,dynamic472=micro))
        self.assertTrue(result["pass_primary"])
        self.assertFalse(result["pass_all"])
        self.assertGreater(result["coarse"]["external"]["upper_pct"],1.)
