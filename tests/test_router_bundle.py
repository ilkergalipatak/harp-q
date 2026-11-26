import unittest

import numpy as np
from harpq.router_bundle import count_stream, packet_price


class RouterBundleTests(unittest.TestCase):
    def test_protect_keeps_live_contents_not_merely_an_initial_hit_count(self):
        from harpq.router_bundle import ExpertSeats
        s=ExpertSeats(2);self.assertEqual(s.token([0,1],True),[(0,True),(1,True)])
        self.assertEqual(s.token([2,0],True),[(1,True),(0,False)])
        self.assertEqual(s.token([0,2],True),[(0,False),(1,False)])
        u=ExpertSeats(2);u.token([0,1],False)
        self.assertEqual(u.token([2,0],False),[(0,True),(1,True)])
        for bad in ([1,1],[0,1,2],[],[True,1]):
            with self.assertRaises(ValueError):s.token(bad,True)

    def test_incoming_miss_must_not_evict_this_tokens_known_hit(self):
        rows=np.array([[0,1],[2,0],[0,2],[3,4]],dtype=np.int16)
        r=count_stream(rows,5,(2,4))
        self.assertEqual(r['serial_misses'],[6,5])
        self.assertEqual(r['protected_misses'],[5,5])
        self.assertEqual(r['overlap'],[1,1,1])  # adjacent intersections of size 0,1,2
        self.assertEqual(r['union4'],[0,0,0,0,0,1])
        self.assertEqual(r['requests'],8)

    def test_layer_and_request_state_are_cold_on_every_replay(self):
        r=np.tile([[0,1]],(4,1))
        self.assertEqual(count_stream(r,4,(2,4))['protected_misses'],[2,2])
        for bad in (r[:3],r.astype('f4'),np.tile([[1,1]],(4,1)),r-1,r+4):
            with self.assertRaises(ValueError):count_stream(bad,4,(2,4))
        for c in ((1,4),(2,5),(4,2),(2,2)):
            with self.assertRaises(ValueError):count_stream(r,4,c)

    def test_expert_byte_price_excludes_padding_from_h2d(self):
        p=packet_price(2048,512)
        self.assertGreater(p['aligned'],p['logical'])
        self.assertEqual(p['aligned']%4096,0)
        self.assertEqual(p['packets'],48)

    def test_positional_shortcut_matches_a_separately_mutated_protected_cache(self):
        rng=np.random.default_rng(19)
        a=np.array([rng.choice(9,4,replace=False) for _ in range(80)])
        got=count_stream(a,9,(4,6,8))
        for i,cap in enumerate((4,6,8)):
            cache=[];misses=0
            for ids in a:
                ids=ids.tolist();hits=set(cache)&set(ids);misses+=len(ids)-len(hits)
                cache=[e for e in cache if e not in hits]
                cache=cache[-(cap-len(ids)):] if cap>len(ids) else []
                cache+=ids
            self.assertEqual(got['protected_misses'][i],misses)
