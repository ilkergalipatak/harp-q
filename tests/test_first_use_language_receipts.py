import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_first_use_language import CAL_INPUT, GPU, H, observed
from harpq.static_lane_twin import first_use_bill


class LanguageReceiptTest(unittest.TestCase):
    def test_compaction_preserves_history_order_and_rejects_an_uncharged_forward(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            f = root/"0.paired.json"
            idle = dict(name="NVIDIA GeForce RTX 4090",uuid=GPU,used_mib=0,util_pct=0)
            rows = []
            for row in range(0,64,8):
                steps = []
                for j in range(9):
                    _,_,paid,calls,_ = first_use_bill("paired",j)
                    steps.append([j,[10*i+j for i in range(row,row+8)],"c"*64,"d"*64,paid>>20,calls,paid])
                rows.append(dict(row=row,steps=steps))
            rec = dict(arm="paired",block=0,gpu=GPU,inputs=CAL_INPUT,panel="language",
                       idle=[idle,idle],high="a"*64,low="b"*64,initial=[0,0],common=13934542848,
                       cold=0,host=1<<30,device=15<<30,events="oom 0\noom_kill 0",
                       rows=rows,scope="P")
            def save():
                f.write_text(json.dumps(rec))
                (root/"guard.0.paired.json").write_text(json.dumps(dict(
                    arm="paired",block=0,receipt=H(f),opened=["common.pack","coupled.pack"])))
            save()
            _,hashes,loss,_ = observed(root,"paired",(rec["high"],rec["low"]))
            self.assertEqual(len(hashes),72)
            np.testing.assert_array_equal(loss,10*np.arange(64)[:,None]+np.arange(9)[None,:])
            rows[-1]["steps"][3][-1]-=4096
            save()
            with self.assertRaises(AssertionError):
                observed(root,"paired",(rec["high"],rec["low"]))
