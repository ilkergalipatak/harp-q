import os
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class IslandTest(unittest.TestCase):
    def test_audit_counts_one_hidden_vector_not_three_matmul_roundtrips(self):
        from audit_k_island import movement
        ks=[f"blk.4.ffn_{r}.weight" for r in ("gate","up","down")]
        other="blk.9.ffn_up.weight"
        idx={n:{"shape":v} for n,v in zip(ks+[other],((512,256),(512,256),(256,512),(512,256)))}
        old=[[n,4*m["shape"][1],4*m["shape"][0],11,12,13] for n,m in idx.items()]
        call=[ks,1024,1024,14,15,16]
        t={"host":[old[-1]],"islands":[call]}
        self.assertEqual(movement(t,old,idx,True),[2,2048,3072,25,27,29])
        with self.assertRaises(ValueError):movement(t|{"islands":[call[:2]+[2048]+call[3:]]},old,idx,True)

    def test_only_gate_of_three_complete_resident_weights_can_start(self):
        from harpq.k_island import island_keys
        ks=tuple(f"blk.8.ffn_{r}.weight" for r in ("gate","up","down"))
        index={k:{"kind":v} for k,v in zip(ks,("Q4_K","Q4_K","Q6_K"))}
        host={k:tuple(range(d)) for k,d in zip(ks,(2,2,3))}
        self.assertEqual(island_keys(ks[0],index,host),ks)
        for k in ks:
            self.assertFalse(island_keys(ks[0],index,{n:v for n,v in host.items() if n!=k}))
            self.assertFalse(island_keys(ks[0],index,host|{k:host[k][:-1]}))
        self.assertFalse(island_keys(ks[1],index,host))

    @unittest.skipUnless(os.environ.get("HARPQ_K_HOST_LIB"),"requires sealed ggml CPU dot and physical CUDA GPU")
    def test_only_hidden_crosses_back_and_numeric_reference_for_both_weight_encodings(self):
        import torch
        from harpq import mixtral_wsl as wsl
        from run_k_aux_memory import GPU
        from harpq.k_anchor import split
        from harpq.k_rows import RowDot
        from k_island_device import IslandCall
        rng=np.random.default_rng(530116)
        keys=tuple(f"blk.7.ffn_{r}.weight" for r in ("gate","up","down"))
        meta={};host={};dot=RowDot(os.environ["HARPQ_K_ROWS_LIB"])
        for k,kind,shape in zip(keys,("Q4_K","Q4_K","Q6_K"),((512,256),(512,256),(256,512))):
            raw=rng.integers(256,size=(int(np.prod(shape))//256,144 if kind=="Q4_K" else 210),dtype="u1")
            raw[:,slice(0,4) if kind=="Q4_K" else slice(-2,None)]=np.tile(np.array([.001],dtype="<f2").view("u1"),2 if kind=="Q4_K" else 1)
            meta[k]=dict(kind=kind,shape=shape);host[k]=split(kind,raw)
        with wsl.gpu_lock(GPU),torch.inference_mode():
            wsl.verify_cuda_mask(GPU)
            x=torch.from_numpy(rng.normal(size=(1,1,256)).astype("f")).cuda()
            def linear(k,a):
                m=meta[k];v=dot(m["kind"],host[k],*m["shape"],a.flatten().cpu().numpy(),"q8x2")
                return torch.from_numpy(v).view(1,1,-1).cuda()
            want=linear(keys[2],torch.nn.functional.silu(linear(keys[0],x))*linear(keys[1],x))
            for native in (False,True):
                parts={k:dot.pack(m["kind"],host[k],*m["shape"]) for k,m in meta.items()} if native else host
                a=IslandCall(keys,x);gate=a.apply(keys[0],x,meta,parts,dot)
                with self.assertRaises(ValueError):a.apply(keys[1],x.clone(),meta,parts,dot)
                up=a.apply(keys[1],x,meta,parts,dot)
                self.assertFalse(gate.is_cuda or up.is_cuda)
                y=a.apply(keys[2],torch.nn.functional.silu(gate)*up,meta,parts,dot)
                self.assertTrue(y.is_cuda);torch.testing.assert_close(y,want,atol=2e-4,rtol=2e-4)
                self.assertEqual(a.bill[:3],[list(keys),1024,1024])
