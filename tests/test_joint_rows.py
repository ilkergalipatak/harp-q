import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from joint_row_audit import check_step,compare_dense
from check_joint_cli import check_rejection
import numpy as np


class JointRowsTests(unittest.TestCase):
    def test_rejection_requires_exact_failure_and_open_without_reads(self):
        err='ValueError: no eligible complete prefix fits 3795927039 aligned weight bytes; quotes=[1898004480, 3795927040, 5693849600, 7591772160]'
        trace='3 openat(AT_FDCWD, "model.embed_tokens.weight.safetensors", O_RDONLY|O_DIRECT) = 7\n'
        check_rejection('',err,trace)
        for a,b,c in [('token',err,trace),('',err,''),('','different',trace),('',err,trace+'3 preadv2(7, ...) = 20480')]:
            with self.assertRaises(ValueError):check_rejection(a,b,c)

    def test_dense_comparison_checks_all_positions_not_only_emitted_tokens(self):
        scores=np.zeros((19,32000),dtype='f4');scores[:,7]=4
        self.assertEqual(compare_dense(scores,scores.copy(),[7]*4),0)
        broken=scores.copy();broken[0,1]=0.1
        with self.assertRaises(ValueError):compare_dense(scores,broken,[7]*4)
        with self.assertRaises(ValueError):compare_dense(scores,scores,[7,7,8,7])

    def test_charge_shared_pages_before_highest_fitting_prefix(self):
        ids=[9,8,9]
        record=dict(prefix=2,quotes=[4096,8192,12288,16384],charged=8192,completed=8192,
                    combined_quotes=[40960,45056,49152,53248],combined_charged=45056,
                    row_io=dict(quoted=36864,charged=36864,returned=36864),fallback_projections=0,
                    columns=3,members=[0],phase='prompt')
        step=dict(ids=ids,row_bytes=32768,counts=dict(ssd_physical=8192),ledger=record)
        self.assertEqual(check_step(step,True,49151,'prompt'),45056)
        for field,value in [('combined_charged',40960),('prefix',3),('charged',4096),
                            ('combined_quotes',[40960,45056,45056,53248]),('row_io',dict(quoted=32768,charged=32768,returned=32768))]:
            changed=copy.deepcopy(step);changed['ledger'][field]=value
            with self.assertRaises(ValueError):check_step(changed,True,49151,'prompt')
