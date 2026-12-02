import unittest
from io import BytesIO
from hashlib import sha256

from harpq.grouped_child import sibling_order, catalog, open_catalog


class GroupedChild(unittest.TestCase):
    def test_every_mask_is_stable_invertible_and_has_only_paid_prefix(self):
        for mask in range(256):
            p=sibling_order(mask)
            k=mask.bit_count()
            self.assertEqual(sorted(p),list(range(8)))
            self.assertEqual(p[:k],tuple(i for i in range(8) if mask&(1<<i)))
            self.assertEqual(p[k:],tuple(i for i in range(8) if not mask&(1<<i)))
        with self.assertRaises(ValueError):
            sibling_order(256)

    def test_catalog_authenticates_layout_dependencies_and_padding(self):
        parts=[b'old manifest',b'means',b'stride']
        pin='ab'*32
        raw=catalog(*parts,pin)
        self.assertEqual(len(raw),4096)
        open_catalog(raw,*parts,pin)
        for bad in (raw[:-1],raw[:-1]+b'x',bytes(4096)):
            with self.assertRaises(ValueError): open_catalog(bad,*parts,pin)
        with self.assertRaises(ValueError): open_catalog(raw,*parts,'00'*32)
        with self.assertRaises(ValueError): open_catalog(raw,*parts[:2],b'other',pin)

    def test_physical_replacement_reconstructs_original_even_when_no_child_bought(self):
        from harpq.grouped_child import reorder, inverse_digest
        src=bytes(range(24))
        masks=bytes([0b00100100,0,255])
        dest=BytesIO()
        reorder(BytesIO(src),dest,masks,1)
        self.assertEqual(dest.getvalue()[:2],bytes([2,5]))
        seen=[]
        dest.seek(0)
        self.assertEqual(inverse_digest(dest,masks,1,lambda i,b:seen.append((i,b))),sha256(src).hexdigest())
        self.assertEqual(seen,list(enumerate(bytes([i]) for i in src)))
        for bad in (src[:-1],src+b'x'):
            with self.assertRaises(ValueError): reorder(BytesIO(bad),BytesIO(),masks,1)

    def test_identical_times_or_different_logits_cannot_win_the_gate(self):
        from harpq.grouped_child import analyze
        from itertools import permutations
        rows=[]
        for r in range(-1,6):
            for arm in list(permutations(("static","harp","group")))[max(0,r)]:
                payload=(1568 if arm=="static" else 1596)<<20
                steps=[dict(ns=100,step=j,payload=payload,guest=payload,kv=262144*(16+j),
                            calls={"static":448,"harp":2352,"group":896}[arm],digest="ad"*32,
                            lz_err=0.,target_err=0.) for j in range(9)]
                rows.append(dict(arm=arm,row=6 if r<0 else r,warm=r<0,steps=steps,
                                 common=13934542848,peak=15<<30,scope="run-test.scope"))
        self.assertFalse(analyze(rows)["keep"])
        for row in rows:
            if row["arm"]=="group":
                for step in row["steps"]: step["ns"]=80
        self.assertTrue(analyze(rows)["keep"])
        rows[-1]["steps"][0]["digest"]="wrong"
        with self.assertRaises(ValueError): analyze(rows)
