import unittest
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import numpy as np
from copy import deepcopy
from hashlib import sha256
from harpq.granite_compact_native import record_bytes,file_extent
from harpq.granite_compact_pair import link
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class NativeImage(unittest.TestCase):
    def test_period_identity_is_not_a_traffic_counter(self):
        from audit_granite_compact_native import arm_receipt
        pin='ab'*32
        metric={'device_peak':421,'decode_reads_file_h2d':[40,500,700],'reads_file_h2d':[85,1200,1500]}
        old=metric|{'decode_reads_file_h2d':[40,600,700],'reads_file_h2d':[85,1400,1500]}
        arm=arm_receipt(metric,old,pin)
        self.assertEqual(arm['period'],pin)
        self.assertEqual(arm['old_decode_reads_file_h2d'],[40,600,700])
        with self.assertRaises(ValueError):arm_receipt(metric,old,1500)

    def test_portable_replay_only_reuses_byte_identical_raw_output(self):
        from audit_granite_compact_native import reuse_exact
        with TemporaryDirectory() as tmp:
            source=Path(tmp)/'old';source.write_bytes(b'fp32')
            target=Path(tmp)/'new';sealed=sha256(b'fp32').hexdigest()
            with self.assertRaises(ValueError):reuse_exact(source,target,'00'*32)
            self.assertFalse(target.exists())
            reuse_exact(source,target,sealed);self.assertEqual(target.read_bytes(),b'fp32')
            other=Path(tmp)/'changed';other.write_bytes(b'other')
            with self.assertRaises(ValueError):reuse_exact(source,other,sealed)
            self.assertEqual(other.read_bytes(),b'other')

    def test_physical_pairs_require_exact_tier_tail_and_unchanged_dma(self):
        from audit_granite_full64 import validate_compact_pairs
        # Disk -> retained GPU W6 upgraded to W8; final RAM W6 needs no file read.
        old=np.zeros((1,3,1,2,1,8),dtype='i8')
        old[0,:,0,:,0,3:5]=np.array([3,4,3])[:,None,None]
        old[0,:,0,:,0,7]=np.arange(3)[:,None]
        old[...,6]=17
        raw=old.swapaxes(3,4).copy()
        raw[0,:,0,0,:,5]=[[851968,425984],[262144,131072],[0,0]]
        observed=np.array([[[0,0,2,1,1,1277952,0],[0,1,2,1,1,393216,1277952],[0,2,2,0,0,0,0]]])
        np.testing.assert_array_equal(validate_compact_pairs(old,raw,observed)[0,:,2],[34,34,34])
        for field in (5,6,7):
            bad=raw.copy();bad[0,1,0,0,1,field]+=1
            with self.assertRaises(ValueError):validate_compact_pairs(old,bad,observed)
        bad=observed.copy();bad[0,1,-1]=0
        with self.assertRaises(ValueError):validate_compact_pairs(old,raw,bad)

    def test_fixed_record_seals_ancestry_and_identity(self):
        parent='00'*32;rows=[]
        for s in range(4):
            h=sha256(bytes([s])).hexdigest();end=link(0,1,s,17,parent,h)
            rows.append(dict(sha=h,crc=17,parent=parent,link=end));parent=end
        self.assertEqual(len(record_bytes(0,1,rows)),4*68)
        for k in ('parent','sha','link'):
            bad=deepcopy(rows);bad[2][k]='ff'*32
            with self.assertRaises(ValueError):record_bytes(0,1,bad)
        with self.assertRaises(ValueError):record_bytes(0,2,rows)

    def test_host_or_gpu_base_skips_only_verified_prefix(self):
        self.assertEqual(file_extent(0,3), (0,1277952))
        self.assertEqual(file_extent(3,4), (1277952,393216))
        self.assertEqual(file_extent(3,3), (0,0))
        with self.assertRaises(ValueError):file_extent(2,4)
