import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
from harpq.device_projection_evidence import CASES, check_cases, compare_call, checked_file, cuda_gate


class ProjectionEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.oracle = np.array([1., -2., 3.], np.float32)
        self.call = dict(matrix='z', requested=2, prefix=2, stop=0, output=self.oracle.tolist(),
            chunks=6, weights=100, ssd=4096, activation_h2d=0, activation_d2h=0, host_status=4,
            status=28, workspace=540, input_bytes=28, output_bytes=12, bias_bytes=0,
            discarded=0, packet_capacity=8192, gpu_reserved=16384, ram_reserved=16384,
            ledger=dict(weights=100,status=28,activation_h2d=0,activation_d2h=0,workspace=540,published=12))

    def compare(self, call):
        return compare_call(call,self.oracle,'z',2,3,7,3,8192,16384)

    def test_complete_case_set_and_no_duplicate(self):
        self.assertIsNone(check_cases(list(CASES)))
        for bad in (list(CASES)[:-1], [*CASES, next(iter(CASES))]):
            with self.assertRaises(ValueError): check_cases(bad)

    def test_strict_oracle_and_independent_ledger(self):
        self.assertEqual(self.compare(self.call), 0.)
        for fields in (dict(output=[1.,-2.01,3.]),dict(output=[[1.,-2.,3.]]),dict(output=[1.,np.nan,3.]),
                       dict(prefix=1),dict(requested=1),dict(gpu_reserved=0),
                       dict(chunks=5),dict(ledger={}),dict(ledger={**self.call['ledger'],'activation_d2h':4})):
            changed=copy.deepcopy(self.call); changed.update(fields)
            with self.assertRaises(ValueError): self.compare(changed)

    def test_require_explicit_cuda_and_identity(self):
        good='HARPQ_ENABLE_CUDA:STRING=ON\nHARPQ_ENABLE_IO_URING:STRING=ON\nCMAKE_CUDA_ARCHITECTURES:STRING=89\nCMAKE_CUDA_HOST_COMPILER:FILEPATH=/usr/bin/g++-12\nCMAKE_CXX_COMPILER:FILEPATH=/usr/bin/g++-12\n'
        self.assertIsNone(cuda_gate(good))
        for wrong in ('AUTO','OFF'):
            with self.assertRaises(ValueError): cuda_gate(good.replace('ON',wrong))
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'summary.json'; path.write_bytes(b'123')
            with self.assertRaises(ValueError): checked_file(path,'0'*64)
