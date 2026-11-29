"""CPU-only toy evidence: use real ledger, array hashes, extents and reducer, not GPU timings."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import audit_mixtral_phase as audit
from mixtral_panel_inputs import LIB
from harpq.checkpoint_block import ATTN,expert_names
from harpq.mixtral_phase import packet_plan
from harpq.mixtral_horizon import ARMS


class HorizonReplayTests(unittest.TestCase):
    def test_full_toy_run_rejects_late_drift_and_missing_final_read_witness(self):
        n=62; ids=np.arange(9*n,dtype='i8').reshape(9,n)
        shapes=dict(hidden=(n,4),router=(n,8),top2=(n,2),key=(1,1,n,1),value=(1,1,n,1))
        names=(*ATTN,*expert_names(0),*expert_names(1))
        chunk=SimpleNamespace(physical_bytes=4096,logical_bytes=1800)
        layouts={k:SimpleNamespace(chunk_count=1,chunks=lambda:[chunk]) for k in names}
        packets={(k,s,0):('harpq_extent',1,j,s*4096,4096) for j,k in enumerate(names) for s in range(3)}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);workers=root/'workers';workers.mkdir()
            jobs=[('bf16',0,'bf16'),*((m,p,m+str(p)) for p in ARMS for m in ('dense','trace'))]
            (root/'workers.log').write_text(''.join(s+' '+k+'\n' for _,_,k in jobs for s in ('starting','completed')))
            for mode,p,name in jobs:
                folder=workers/name;folder.mkdir()
                data=[];lines=[]
                for i in range(9):
                    hid=np.ones(shapes['hidden'],dtype='f4')
                    if p:hid+=.08 if p in (33,32) else .1
                    if p==32:
                        hid[6:]=1.11;hid[-8:]=1.2 if i else 1.9
                    v=np.full(shapes['value'],p%10,dtype='f4');v[:,:,:6]=p//10
                    val=dict(hidden=hid,key=np.zeros_like(v),value=v,
                             top2=np.tile(np.array([0,1],dtype='i8'),(n,1)),
                             router=np.tile(np.arange(8,0,-1,dtype='f4'),(n,1)))
                    np.savez(folder/f'{i}.npz',**val)
                    steps=[]
                    if mode=='trace':
                        for pos in (0,*range(6,n)):
                            depth=p//10 if not pos else p%10
                            def group(q):return dict(requests=q,ssd_physical=4096*q,weight_h2d=1800*q)
                            steps.append(dict(att=group(4+2*depth),expert=group(12)))
                        for e in packet_plan(p,i,val['top2'].tolist(),layouts,packets,n):
                            lines.append(' '.join(map(str,e))+'\n')
                    data.append(dict(hashes={k:sha256(a.tobytes()).hexdigest() for k,a in val.items()},
                                     steps=steps,clocks=[]))
                (folder/'report.json').write_text(json.dumps(dict(mode=mode,p=p,panel='toy',lib=LIB,
                    receipt=audit.RECEIPT,device='NVIDIA GeForce RTX 4090',data=data)))
                (workers/(name+'.stderr')).write_text(''.join(lines))
            args=SimpleNamespace(root=root,long_decode=True)
            report=audit.replay(args,ids,'toy',layouts,packets,shapes)
            self.assertFalse(report['fidelity']['advance'])
            self.assertAlmostEqual(report['fidelity']['excess_growth']['mean'],.09,places=5)
            self.assertEqual(report['arms'][32]['categories'][1],{'same':448})
            self.assertNotIn('clocks',report['arms'][32])
            from harpq import mixtral_wsl as wsl
            gpu='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'
            args.wsl_gpu=gpu
            sample=wsl.check_snapshot(gpu,f'{gpu}, NVIDIA GeForce RTX 4090, 386, 0','')
            for _,_,name in jobs:
                f=workers/name/'report.json'
                f.write_text(json.dumps(json.loads(f.read_text()) | dict(profile=wsl.PROFILE,wsl_gpu=gpu,
                        torch='2.7.1+cu126',lib=wsl.TRACE_SHA)))
                (workers/(name+'.gpu.json')).write_text(json.dumps([sample,sample]))
            wsl_report=audit.replay(args,ids,'toy',layouts,packets,shapes)
            self.assertEqual(wsl_report['fidelity'],report['fidelity'])
            self.assertEqual(wsl_report['wsl_gpu'],gpu)
            samples=workers/'trace32.gpu.json'
            samples.write_text(json.dumps([sample, dict(sample,used_mib=8192)]))
            with self.assertRaisesRegex(ValueError,'GPU admission'):
                audit.replay(args,ids,'toy',layouts,packets,shapes)
            samples.write_text(json.dumps([sample,sample]))
            last=workers/'trace32.stderr'
            lines=last.read_text().splitlines(True)
            last.write_text(''.join(lines[:-2]+lines[-1:]))
            with self.assertRaisesRegex(ValueError,'direct I/O witness'):
                audit.replay(args,ids,'toy',layouts,packets,shapes)
