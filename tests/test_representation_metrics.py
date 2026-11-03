import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harpq.representation_diagnostic import DiagnosticPair
from harpq.representation_metrics import local_metrics, realized_statistics
from harpq.representation_artifacts import read_probe
from harpq.representation_protocol import matrix_names
from harpq.integrity import sha256_file


class RepresentationMetricsTests(unittest.TestCase):
    def test_probe_binding_and_payload_integrity(self):
        protocol = dict(sample_rows=list(range(256)),teacher={'dtype':'float16'},
                        probe_token_sha256='a'*64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for i,name in enumerate(matrix_names()):
                file = f'input-{i:03d}.npz'
                np.savez(root/file,samples=np.ones((256,2),np.float32))
                entries.append(dict(name=name,file=file,sha256=sha256_file(root/file),
                                    observed_tokens=32768,sampled_tokens=256))
            record = dict(schema='harpq-representation-probe-v1',source_commit='b'*40,
                prepared_sha256='c'*64,protocol_sha256='d'*64,backend='torch_dense_fp16_teacher',
                entries=entries,**protocol)
            path = root/'collection.json'
            path.write_text(json.dumps(record))
            args = (path,sha256_file(path),'c'*64,'d'*64,protocol)
            self.assertEqual(read_probe(*args),record)
            for field,value in [('prepared_sha256','e'*64),('sample_rows',[1]),
                                ('entries',entries[:-1]),('teacher',{}),('backend','cpu')]:
                path.write_text(json.dumps(record|{field:value}))
                with self.assertRaises(ValueError):
                    read_probe(path,sha256_file(path),'c'*64,'d'*64,protocol)
            path.write_text(json.dumps(record))
            (root/entries[0]['file']).write_bytes(b'corrupt')
            with self.assertRaises(ValueError):
                read_probe(*args)
            self.assertEqual(read_probe(*args,verify_payloads=False),record)

    def test_full_diagonal_and_signed_oracle(self):
        w = np.array([[1.,-2.],[0.,3.]])
        q = np.array([[2.,-1.],[1.,1.]])
        x = np.array([[1.,2.],[-2.,3.],[4.,-1.]])
        result = local_metrics(w,q,x)
        full = sum(sum((sum(x[t,k]*(q[j,k]-w[j,k]) for k in range(2)))**2
                       for j in range(2)) for t in range(3))/6
        diag = sum((q[j,k]-w[j,k])**2*sum(x[t,k]**2 for t in range(3))/3
                   for j in range(2) for k in range(2))/2
        ref = np.mean((x@w.T)**2)
        self.assertAlmostEqual(result['output_error_energy'],full)
        self.assertAlmostEqual(result['diagonal_error_energy'],diag)
        self.assertAlmostEqual(result['full_to_diagonal_ratio'],full/diag)
        self.assertAlmostEqual(result['output_relative_mse'],full/ref)
        self.assertEqual(result['signed_weight_bias'],.25)
        self.assertEqual(result['positive_weight_mse'],2.5)
        self.assertEqual(result['negative_weight_mse'],1.)
        self.assertEqual(result['positive_weights'],2)
        self.assertEqual(result['negative_weights'],1)

    def test_zero_energy_and_zero_error_are_not_conflated(self):
        zero = np.zeros((2,2))
        result = local_metrics(zero,zero,np.ones((3,2)))
        self.assertIsNone(result['output_relative_mse'])
        self.assertIsNone(result['full_to_diagonal_ratio'])
        self.assertEqual(local_metrics(np.ones((2,2)),np.ones((2,2)),np.ones((3,2)))
                         ['output_relative_mse'],0.)
        with self.assertRaises(ValueError):
            local_metrics(zero,np.full((2,2),np.nan),np.ones((3,2)))

    def test_realized_codes_collisions_and_padding(self):
        # Only row0, columns0..3 are real; all other padded codes must be excluded.
        indices = np.zeros((2,128,128),np.uint8)
        indices[0,0,:4] = [0,1,2,3]
        indices[1,0,:4] = [3,2,1,0]
        scales = np.ones((2,128),np.float16)
        pair = DiagnosticPair('A05',(1,4),indices,scales,np.zeros((17,2)))
        p1,p2 = (realized_statistics(pair,p) for p in (1,2))
        self.assertEqual(p1['used_code_counts'],{'4':1})
        self.assertEqual(p2['used_code_counts'],{'4':1})
        self.assertEqual(p1['unique_decoded_sum_counts'],{'4':1})
        self.assertEqual(p2['unique_decoded_sum_counts'],{'1':1})
        self.assertEqual(p2['endpoint_fraction'],[.5,.5])
        self.assertEqual(p2['valid_weights'],4)
        self.assertEqual(p2['groups'],1)
        self.assertEqual(p2['scale2_over_scale1'],dict(min=1.,median=1.,max=1.,undefined=0))

    def test_zero_scales_and_balanced_grid(self):
        indices = np.tile(np.arange(128,dtype=np.uint8)%4,(2,128,1))
        for condition in ('A05','S10'):
            pair = DiagnosticPair(condition,(1,128),indices,np.zeros((2,128),np.float16),
                                  np.zeros((17,2)))
            result = realized_statistics(pair,2)
            self.assertEqual(result['unique_decoded_sum_counts'],{'1':1})
            self.assertEqual(result['scale2_over_scale1'],dict(min=None,median=None,max=None,undefined=1))
            with self.assertRaises(ValueError):
                realized_statistics(pair,3)
