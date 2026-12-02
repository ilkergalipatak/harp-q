import unittest
from harpq.wide_live import layout, transfers, unpack_prefix


class WideTests(unittest.TestCase):
    def test_depth_changes_after_second_slot(self):
        cells = [layout(i) for i in range(30)]
        self.assertEqual([len_ for _, len_, _ in cells[:3]], [558112, 558112, 418848])
        self.assertEqual([h for _, _, h in cells], [4]*2+[3]*28)
        self.assertEqual(sum(v for _, v, _ in cells), 12843968)
        self.assertTrue(all(a+n == b for (a,n,_),(b,_,_) in zip(cells,cells[1:])))
        with self.assertRaises(ValueError): layout(30)

    def test_faults_leave_holes_and_only_verified_bytes_are_sent(self):
        rank = list(range(60,30,-1))
        slots, spans = transfers(rank, [rank[3],rank[0],rank[4]])
        self.assertEqual(slots[rank].tolist(), [0,-1,-1,3,4]+[-1]*25)
        self.assertEqual(spans, [(0,558112),(layout(3)[0],2*418848)])
        self.assertEqual(transfers(rank,rank)[1], [(0,12843968)])
        self.assertEqual(transfers(rank,[])[1], [])
        with self.assertRaises(ValueError): transfers([1]*30,[])
        with self.assertRaises(ValueError): transfers(rank,[111])

    def test_route_receipt_separates_cosmetic_order_from_changed_precision(self):
        import sys
        from pathlib import Path
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        from audit_wide_live import compare_route
        r=list(range(30))
        for pair,expected in [((2,3),[0,0,1]),((0,2),[0,1,1])]:
            x=r.copy();a,b=pair;x[a],x[b]=x[b],x[a]
            self.assertEqual(compare_route(x,r),expected)
        self.assertEqual(compare_route([90,*r[1:]],r),[1,1,1])
        with self.assertRaises(ValueError):compare_route([1]*30,r)

    def test_bad_prefix_never_reaches_frame_decoder(self):
        from harpq.channel_bands import LEAF
        self.assertIsNone(unpack_prefix(bytes(3*LEAF), ['00'*32]*6, 3, 'up','down',0,bytes(32),None))
        self.assertIsNone(unpack_prefix(bytes(2*LEAF), ['00'*32]*6, 3, 'up','down',0,bytes(32),None))

    def test_prefix_budget_ancestry_and_independent_tail_corruption(self):
        from hashlib import sha256
        from harpq.w2_first import length,wrap
        from harpq.channel_bands import band_frame
        parent=sha256(b'up G0 frame').digest();root=sha256(b'down G0 column').digest()
        bodies=[bytes([8])*length(4096,'t1')]
        frames=[wrap('up',128,4096,'t1',parent,bodies[0])]
        ancestor=root
        for j in (1,2,3):
            bodies.append(bytes([j])*(32*length(128,f't{j}')))
            frames.append(band_frame('down',1,j,ancestor,bodies[j]))
            ancestor=sha256(frames[-1]).digest()
        pins=[root.hex(),sha256(b''.join(frames)).hexdigest(),*[sha256(v).hexdigest() for v in frames]]
        from harpq.integrity import crc32c
        def decode(fr,h,p=parent):
            return unpack_prefix(b''.join(fr[:h]),pins,h,'up','down',1,p,crc32c)
        for h in (3,4):self.assertEqual(decode(frames,h),b''.join(bodies[:h]))
        frames[-1]=frames[-1][:-1]+b'\x01'
        self.assertEqual(decode(frames,3),b''.join(bodies[:3]))
        self.assertIsNone(decode(frames,4))
        self.assertIsNone(decode(frames,3,bytes(32)))

    def test_proof_does_not_cache_bytes_or_accept_changed_leaf_or_parent(self):
        from hashlib import sha256
        from harpq.wide_live import PrefixProof
        from harpq.w2_first import wrap,length
        from harpq.channel_bands import band_frame
        from harpq.integrity import crc32c
        up,down='up','down';root=sha256(b'down').digest();parent=sha256(b'up').digest()
        parts=[bytes(length(4096,'t1'))];fs=[wrap(up,0,4096,'t1',parent,parts[0])];anc=root
        for j in range(1,4):
            parts.append(bytes([j])*(32*length(128,f't{j}')))
            fs.append(band_frame(down,0,j,anc,parts[-1]));anc=sha256(fs[-1]).digest()
        pins=[root.hex(),sha256(b''.join(fs)).hexdigest(),*[sha256(f).hexdigest() for f in fs]]
        proof=PrefixProof()
        def run(h,p=parent):return proof.open(b''.join(fs[:h]),pins,h,up,down,0,p,crc32c)
        for h,hit in [(3,False),(3,True),(4,False),(3,True),(4,True)]:
            self.assertEqual(run(h),(b''.join(parts[:h]),hit))
        self.assertEqual(run(3,bytes(32)),(None,False))
        fs[2]=fs[2][:-1]+b'\x01'
        self.assertEqual(run(3),(None,False))
        self.assertEqual(len(proof.seen),1)
