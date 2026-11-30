import os,sys,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


class StageBudgetTest(unittest.TestCase):
    def test_memory_win_is_not_speed_win_and_checks_every_live_allocation_pair(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from audit_k_stage_budget import memory_gate
        def case(steady):return dict(gaps=[10]*7,first=10,peak=4<<30,
            mem=[[steady,128<<20,128<<20,128<<20] for _ in range(8)])
        a=[case(120<<20) for _ in range(4)];b=[case(56<<20) for _ in range(4)]
        v=memory_gate(a,b);self.assertTrue(v["memory_pass"]);self.assertFalse(v["passed"])
        b[0]["mem"][1][0]+=1;self.assertFalse(memory_gate(a,b)["memory_pass"])

    def test_allowance_includes_two_fallback_slots_and_never_rehomes_host_ffn(self):
        from harpq.k_stage_budget import stage_plan
        keys=[f"blk.{i}.attn_v.weight" for i in range(3)]
        costs=dict.fromkeys(keys,10);costs["blk.0.ffn_gate.weight"]=25;costs["blk.1.ffn_up.weight"]=100
        slots=dict.fromkeys(costs,"ram");slots["blk.1.ffn_up.weight"]="gpu"
        self.assertEqual(stage_plan(costs,slots,25),(10,tuple(keys)))
        costs["blk.0.ffn_gate.weight"]=20
        self.assertEqual(stage_plan(costs,slots,20),(10,tuple(keys[:2])))
        with self.assertRaises(ValueError):stage_plan(costs,slots,19)
        with self.assertRaises(ValueError):stage_plan(costs,slots|{keys[0]:"disk"},20)

    @unittest.skipUnless(os.environ.get("HARPQ_K_FUSED_LIB"),"requires physical GPU 0, verified split planes and O_DIRECT")
    def test_cold_partial_then_full_ram_and_move_only_at_demand(self):
        import torch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from k_stage_budget_device import StageBudgetResident
        from harpq.k_anchor import split,put
        from harpq.integrity import crc32c,sha256_file
        from run_k_aux_memory import GPU,wsl
        from harpq.k_resident import cost
        rng=np.random.default_rng(7321)
        n="blk.0.attn_v.weight";ff="blk.0.ffn_gate.weight"
        with wsl.gpu_lock(GPU),TemporaryDirectory() as tmp:
            wsl.verify_cuda_mask(GPU);root=Path(tmp);idx={}
            for key,r in ((n,128),(ff,512)):
                raw=rng.integers(256,size=(r,144),dtype="u1");raw[:,:4]=np.array([.007,.006],"<f2").view("u1")
                idx[key]=put(root,key,"Q4_K",r,256,split("Q4_K",raw))
            lib=os.environ["HARPQ_K_HOST_LIB"]
            e=StageBudgetResident(root,idx,{"a":n,"f":ff},crc32c,ram=1<<20,gpu=0,extra=0,
                host_lib=lib,host_sha=sha256_file(lib),host_mode="q8x2",library=os.environ["HARPQ_K_FUSED_LIB"])
            try:
                e.slots=dict.fromkeys(idx,"ram");e.capacity=e.staging_capacity();e.configure_stage("keep")
                tail=root/(n+".1");tail.rename(root/"late")
                self.assertEqual(len(e.planes(n,2)),1);self.assertNotIn(n,e.host)
                (root/"late").rename(tail);first=e.planes(n,2);self.assertIn(n,e.host);self.assertNotIn(n,e.device)
                e.reset();e.in_block=True
                e.planes(n,1);e.ring.release()
                self.assertIn(n,e.host);self.assertNotIn(n,e.device)
                got=e.planes(n,2);self.assertNotIn(n,e.host);self.assertIn(n,e.device)
                self.assertEqual(e.moves,[[n,cost(n,idx[n])[1]]])
                for a,b in zip(first,got,strict=True):self.assertTrue(torch.equal(a,b))
                self.assertEqual(len(e.planes(n,2)),2);self.assertEqual(e.traffic[-1],[n,2,0,0])
            finally:
                if e.ring:e.ring.close()
                e.ahead.close()
                if hasattr(e.reader,"close"):e.reader.close()
