import unittest
import os
from tempfile import TemporaryFile
import numpy as np
from harpq.recoverable_pairs import centers, purchase, receipt
from harpq.recoverable_pairs import seal_pair, read_pair, quality, role_plans, confirm
from harpq.recoverable_roles import role_record, verified_parent, read_child


class RecoverablePairs(unittest.TestCase):
    def test_frozen_plans_reject_a_different_equal_price_placement(self):
        from harpq.recoverable_pairs import checked_plan
        stride = purchase(np.zeros((32,112)))["stride"]
        wire = np.packbits(stride, bitorder="little").tobytes()
        self.assertEqual(checked_plan("stride", wire), wire)
        with self.assertRaises(ValueError):
            checked_plan("stride", np.packbits(np.roll(stride,1,axis=1),bitorder="little").tobytes())
        for k, m in role_plans().items():
            wire = np.packbits(m,bitorder="little").tobytes()
            self.assertEqual(checked_plan(k,wire),wire)

    def test_independent_roles_same_budget_without_hiding_the_odd_child(self):
        masks = role_plans()
        for m in masks.values():
            self.assertEqual(m.shape,(32,112,2))
            self.assertEqual(int(m.sum()),3807)
        self.assertTrue(masks["up"][:,:,1].all())
        self.assertTrue(masks["gate"][:,:,0].all())
        np.testing.assert_array_equal(masks["up"][:,:,0].sum(1),[7]*31+[6])
        np.testing.assert_array_equal(masks["up"][:,:,::-1],masks["gate"])
        self.assertEqual(np.count_nonzero(masks["checker"].sum(2)==1),3584-223)
        self.assertEqual(np.count_nonzero(masks["paired"].sum(2)==1),1)

    def test_child_cannot_be_transplanted_to_another_parent_or_role(self):
        p = bytes([29])*327680
        g, u = b"a"*131072, b"b"*131072
        rec = role_record(p,g,u)
        self.assertEqual(len(rec),108)
        with TemporaryFile() as f:
            f.write(g+u); f.flush()
            h = verified_parent(rec,p)
            self.assertEqual(read_child(f.fileno(),0,0,rec,h),g)
            self.assertEqual(read_child(f.fileno(),0,1,rec,h),u)
            # Even with the original payload and CRC, the role-bound digest must fail.
            swapped = rec[:36]+rec[72:]+rec[36:72]
            os.pwrite(f.fileno(),u+g,0)
            with self.assertRaises(ValueError): read_child(f.fileno(),0,0,swapped,h)
            with self.assertRaises(ValueError): verified_parent(rec,bytes(len(p)))
    def test_quality_gate_rejects_a_bad_half_despite_good_pooled_mean(self):
        rows = {k:np.full(64, 3.2) for k in ("fitted","stride","shift","previous","external","mid","base","full","q4")}
        rows["fitted"] -= .1
        self.assertTrue(quality(rows)["pass"])
        rows["fitted"][1:32:2] += .101
        result = quality(rows)
        self.assertLess(result["effects"]["stride"]["point_pct"], 0)
        self.assertFalse(result["pass"])

    def test_confirmation_reassembles_strata_before_testing_halves(self):
        ref = np.full((4,64),3.)
        x = ref.copy()
        x[:,:32] += np.log1p(.011)
        x[:,32:] -= np.log1p(.011)
        r = confirm(x,ref)
        self.assertAlmostEqual(r["halves"][0],1.1)
        self.assertAlmostEqual(r["point_pct"],0)
        self.assertFalse(r["pass"])
        self.assertTrue(confirm(ref,ref)["pass"])
        with self.assertRaises(ValueError): confirm(ref[:2],ref)
    def test_real_offset_parent_only_works_without_any_child_descriptor(self):
        p, c = bytes(327680), bytes(262144)
        parent = bytes([97])*len(p)
        child = bytes([43])*len(c)
        with TemporaryFile() as bp, TemporaryFile() as cp:
            bp.write(p+parent); cp.write(c+child); bp.flush(); cp.flush()
            record = seal_pair(parent,child)
            self.assertEqual(read_pair(bp.fileno(),None,1,record), (parent,None))
            self.assertEqual(read_pair(bp.fileno(),cp.fileno(),1,record), (parent,child))
            with self.assertRaises(ValueError): read_pair(bp.fileno(),cp.fileno(),0,record)
            os.pwrite(cp.fileno(),b'!',len(c))
            with self.assertRaises(ValueError): read_pair(bp.fileno(),cp.fileno(),1,record)
            with self.assertRaises(ValueError): read_pair(bp.fileno(),None,1,record[:-1]+bytes([record[-1]^1]))

    def test_mean_low_digit_is_conditional_not_a_nibble_mean(self):
        counts = np.zeros((32,2,16),np.int64)
        counts[...,2] = 1
        counts[...,4:8] = [2,0,0,2]
        counts[...,15] = 1
        mu = centers(counts)
        self.assertEqual(mu.dtype, np.dtype("<f4"))
        np.testing.assert_array_equal(mu[22,1], [2,1.5,1.5,3])
        with self.assertRaises(ValueError): centers(-counts)

    def test_masks_have_equal_fixed_byte_price_and_stable_ties(self):
        s = np.ones((32,112))
        s[:,111] = 3
        sel = purchase(s)
        for k in ("fit","shift","stride"):
            m = sel[k]
            self.assertEqual(m.dtype, np.bool_)
            self.assertEqual(m.sum(),1904)
            np.testing.assert_array_equal(m.sum(1),[59,60]*16)
        self.assertEqual(np.flatnonzero(sel["fit"][0]).tolist(),list(range(58))+[111])
        np.testing.assert_array_equal(sel["shift"],np.roll(sel["fit"],56,axis=1))
        with self.assertRaises(ValueError): purchase(s*np.nan)

    def test_reader_must_prove_coordinates_not_just_same_byte_total(self):
        m = purchase(np.ones((32,112)))["stride"]
        rows = [[i,112*327680,np.flatnonzero(r).tolist(),int(r.sum())*262144] for i,r in enumerate(m)]
        self.assertEqual(receipt(m,rows), (1174405120,499122176))
        rows[0][2] = rows[0][2][::-1]
        with self.assertRaises(ValueError): receipt(m,rows)
