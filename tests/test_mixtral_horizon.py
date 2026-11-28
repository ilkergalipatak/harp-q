import unittest
import numpy as np

from harpq import mixtral_horizon as h


class HorizonTests(unittest.TestCase):
    def test_native_scheduler_and_witness_cover_last_decode_but_legacy_rejects_it(self):
        from harpq.mixtral_phase import frames,depths,packet_plan
        from harpq.checkpoint_block import ATTN,expert_names
        from types import SimpleNamespace
        rows=[[1,2]]*62
        self.assertEqual(len(list(frames(rows,62))),57)
        self.assertEqual(depths(32,61,62),2)
        with self.assertRaises(ValueError):depths(32,61)
        with self.assertRaises(ValueError):depths(42,61,62)
        names=[*ATTN,*expert_names(1),*expert_names(2)]
        ls={n:SimpleNamespace(chunk_count=1) for n in names}
        ps={(n,s,0):('harpq_extent',1,i,s,4096) for i,n in enumerate(names) for s in range(3)}
        seq=list(packet_plan(32,8,rows,ls,ps,62))
        end=seq.index(('harpq_moe_end',32,0))
        self.assertIn(ps[ATTN[2],2,0],seq[:end])
        self.assertNotIn(ps[ATTN[2],2,0],seq[end:])
        self.assertEqual(seq[-1],('harpq_moe_end',32,61))

    def test_offline_plan_does_not_touch_a_device_or_create_a_run(self):
        import json,os,subprocess,sys,tempfile
        from pathlib import Path
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'must-stay-absent'
            proc=subprocess.run([sys.executable,str(repo/'scripts/run_mixtral_phase.py'),'--long-decode',
                '--plan','--root',str(root),'--panel','P','--package','Q','--shard','S','--trace','T'],
                cwd=repo,env=dict(os.environ,PYTHONPATH='src:scripts',PATH=''),check=True,capture_output=True,text=True)
            commands=json.loads(proc.stdout)
            self.assertFalse(root.exists())
            self.assertEqual([c[2:4] for c in commands],
                             [['bf16','0'],*[ [m,str(p)] for p in h.ARMS for m in ('dense','trace')]])
            self.assertEqual(['--shard' in c for c in commands],[True]+[False]*6)
            self.assertTrue(all('--long-decode' in c for c in commands))

    def test_handoff_wrapper_only_plans_on_mac_and_uses_existing_assets(self):
        import json,os,subprocess,sys
        from pathlib import Path
        repo=Path(__file__).resolve().parents[1]
        r=subprocess.run(['/bin/bash',str(repo/'scripts/mixtral_horizon_linux.sh'),'--plan'],
                         env=dict(os.environ,PYTHON=sys.executable),cwd=repo,text=True,capture_output=True)
        self.assertEqual(r.returncode,0,r.stderr)
        cmds=json.loads(r.stdout)
        self.assertEqual(len(cmds),7)
        self.assertTrue(cmds[0][-1].endswith('model-00001-of-00019.safetensors'))
        self.assertTrue(all('--fast' not in c for c in cmds))

    def test_new_requests_warmup_and_all_56_decode_positions_are_fixed(self):
        source=np.arange(64*65,dtype=np.int64).reshape(64,65)
        ids=h.choose(source)
        self.assertEqual(ids.shape,(9,62))
        np.testing.assert_array_equal(ids,source[[63,3,11,19,27,36,43,51,59],:62])
        self.assertTrue(set(ids.ravel()).isdisjoint(source[[0,5,15,25,35,45,55]].ravel()))
        source[3]=source[11]
        with self.assertRaises(ValueError):h.choose(source)

    def test_error_is_per_token_and_keeps_the_last_position(self):
        gold=np.tile([3.,4.],(62,1));arm=gold.copy()
        arm[:6]*=99;arm[6]*=2;arm[-1]*=3
        err=h.token_errors(arm,gold)
        np.testing.assert_array_equal(err[[0,-1]], [1.,2.])
        self.assertEqual(len(err),56)
        for bad in [gold[:-1],gold*np.nan,gold*0]:
            with self.assertRaises(ValueError):h.token_errors(arm,bad)

    def test_signed_paired_drift_does_not_confuse_harder_tokens_with_policy_drift(self):
        err=np.tile(np.linspace(.1,.3,56),(8,1))
        r=h.fidelity(err,err+.005,err)
        self.assertTrue(r['advance'])
        np.testing.assert_allclose(r['excess_growth']['per_context'],0.,atol=1e-14)
        growing=err.copy();growing[:,-8:]+=.07
        r=h.fidelity(err,growing,err)
        self.assertFalse(r['advance'])
        self.assertAlmostEqual(r['excess_growth']['mean'],.07)
        np.testing.assert_allclose(r['excess_growth']['paired_interval'],[.07,.07])
        with self.assertRaises(ValueError):h.fidelity(err[:7],growing,err)
