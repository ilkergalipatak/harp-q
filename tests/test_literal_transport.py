from hashlib import sha256
import unittest
from harpq.literal_transport import geometry, literal_group


class LiteralTransportTest(unittest.TestCase):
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
