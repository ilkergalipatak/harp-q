from hashlib import sha256
import unittest
from harpq.literal_transport import geometry, hybrid_extent, literal_group


class LiteralTransportTest(unittest.TestCase):
    def test_hybrid_keeps_each_optional_fee_and_reprices_all_physical_offsets(self):
        ends=[0,0,0]
        for k in range(448):
            odd=k//14%2
            for stage in range(2 if odd else 3):
                off,n=hybrid_extent(k,stage)
                self.assertEqual(off,ends[stage])
                self.assertEqual(n,(2625536,1101824 if odd else 1118208,987136)[stage])
                ends[stage]+=n
        self.assertEqual(sum(ends)+73728,1894719488)
        self.assertEqual(133*hybrid_extent(14,1)[1]+84*hybrid_extent(0,2)[1],229462016)
        for key in ((14,2),(448,1),(-1,0),(0,3)):
            with self.assertRaises(ValueError):
                hybrid_extent(*key)
    def test_literal_frame_chains_previous_wire_and_never_reads_odd_tail(self):
        raw=[bytes([i])*16 for i in range(3)]
        pins=[sha256(v).hexdigest() for v in raw]
        args=[]
        def frame(k,s,v,body,dep):
            args.append((k,s,v,body,dep))
            return dep+body
        values=list(literal_group(1,1,[16]*3,pins,lambda k,s:raw[s],frame))
        self.assertEqual([s for s,_ in values],[0,1])
        self.assertEqual(args[0][3:],(b"\x00"+raw[0],bytes(32)))
        self.assertEqual(args[1][4],sha256(values[0][1]).digest())
        with self.assertRaises(ValueError):
            list(literal_group(0,1,[16]*3,pins,lambda k,s:raw[1],frame))
    def test_whole_bank_and_real_forward_geometry_charge_header_and_index(self):
        self.assertEqual(geometry(),(1898389504,1658433536))
