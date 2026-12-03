import unittest
from itertools import combinations
from random import Random

from harpq.ram_exchange import choose_exchange, VerifiedPairs


class ExchangeTest(unittest.TestCase):
    def test_placement_agrees_with_exhaustive_small_inventories(self):
        rng=Random(311)
        for _ in range(48):
            sizes={i:rng.randint(1,12) for i in range(7)}
            block,slots=rng.randint(2,8),rng.randint(1,6)
            allowed=[]
            for count in range(1,8):
                for pick in combinations(sizes,count):
                    size=sum(sizes[i] for i in pick)
                    if size%block==0 and size<=slots*block:
                        allowed.append((-size,count,pick))
            if not allowed:
                with self.assertRaises(ValueError):choose_exchange(sizes,block,slots)
                continue
            neg,_,expected=min(allowed)
            chosen,indices=choose_exchange(sizes,block,slots)
            self.assertEqual(chosen,expected)
            self.assertEqual(len(set(indices))*block,-neg)
            self.assertTrue(all(0<=i<slots for i in indices))

    def test_equal_total_cannot_hide_a_misplaced_read_or_lost_proof(self):
        from harpq.exchange_receipt import check_step
        p,n,d=369819648,99,22; h=["a"*64,"b"*64]
        common=597491712+p;gate=(1596<<20)-p
        step=dict(step=4,common=[common,44+d],gates=[gate,448-n],guest=common+gate,
                  held=210<<20,reserved=2560<<20,kv_bytes=262144*20,hashes=h,ns=1,
                  packed_cache=1073479680,entries=87,projection_h2d=[997982208,73],
                  ram_bytes=400490496-p,ram_entries=29-d,ram_hits=[400490496-p,29-d],
                  pairs=[p,n],pair_hits=[p,n])
        check_step(step,4,h)
        for patch in (dict(common=[common+1,44+d],gates=[gate-1,448-n]),
                      dict(pair_hits=[p,n-1]),dict(hashes=h[::-1])):
            with self.assertRaises(ValueError):check_step(dict(step,**patch),4,h)

    def test_exact_whole_groups_prefer_largest_then_fewest_then_earliest(self):
        self.assertEqual(choose_exchange({"a":3,"b":3,"c":2,"d":4},6,1), (("a","b"),(0,)))
        self.assertEqual(choose_exchange({"a":2,"b":2,"c":4},4,1), (("c",),(0,)))
        self.assertEqual(choose_exchange({"a":5,"b":1,"c":1},3,7), (("a","b"),(0,3)))
        with self.assertRaises(ValueError):choose_exchange({"x":2},3,10)

    def test_pair_is_owned_only_after_both_checks_then_hits_in_order(self):
        raw=bytearray(b"ab"); buf=VerifiedPairs([16],(2,1))
        def read(k,r):return raw if not k else b"c"
        self.assertEqual(buf.read(0,16,read),b"ab")
        self.assertFalse(buf.values);raw[:]=b"zz"
        with self.assertRaises(ValueError):buf.read(1,8,read)
        self.assertEqual(buf.read(1,16,read),b"c")
        self.assertEqual(buf.bytes,3)
        never=lambda *_:self.fail("unexpected refill")
        self.assertEqual(buf.read(0,16,never),b"ab")
        with self.assertRaises(ValueError):buf.read(0,16,never)
        self.assertEqual(buf.read(1,16,never),b"c")
        self.assertEqual((buf.hit_bytes,buf.hits),(3,1))
        buf.clear();self.assertEqual((buf.bytes,buf.hits),(0,0))

    def test_failed_middle_or_wrong_length_never_admitted(self):
        buf=VerifiedPairs([0],(1,1))
        def corrupt(k,r):
            if k:raise OSError("bad proof")
            return b"a"
        buf.read(0,0,corrupt)
        with self.assertRaises(OSError):buf.read(1,0,corrupt)
        self.assertEqual(buf.bytes,0);self.assertIsNone(buf.pending)
        with self.assertRaises(ValueError):buf.read(0,0,lambda *_:b"ab")
        self.assertFalse(buf.values)
