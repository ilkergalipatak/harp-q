from hashlib import sha256
import unittest
from harpq.granite_frame_seal import certify,check_active
from harpq.granite_rtn_wire import frame,length
from harpq.integrity import crc32c


class FrameSealTests(unittest.TestCase):
    def test_require_one_active_table_and_no_phase_instrumentation(self):
        marker='GNCERT HQGF0001 1572904'
        check_active(['GNFEED 0 0 4 5',marker])
        for bad in ([],[marker,marker],[marker+'0'],[marker,'GNPHASE 0 0']):
            with self.assertRaises(ValueError):check_active(bad)

    def test_certified_output_links_every_individual_padded_frame(self):
        zero=[bytes(32)]*8;name='trained';cols=128
        def pack(s,parents):
            return [frame(name,j*128,cols,s,parents[j],bytes([j+1])*length(cols,s)) for j in range(8)]
        frames=pack(0,zero);image=b''.join(frames)
        links=certify(name,cols,0,image,sha256(image).hexdigest(),zero,crc32c)
        self.assertEqual(links,[sha256(f).digest() for f in frames])
        residual=b''.join(pack(1,links))
        self.assertEqual(len(certify(name,cols,1,residual,sha256(residual).hexdigest(),links,crc32c)),8)
        for raw,pin,parents in [(residual,'0'*64,links),(residual,sha256(residual).hexdigest(),links[::-1]),
                                (residual[:-1],sha256(residual[:-1]).hexdigest(),links)]:
            with self.assertRaises(ValueError):certify(name,cols,1,raw,pin,parents,crc32c)
        # Even a matching *new* stage digest must not bless a malformed frame at enrollment.
        for i in (0,85,116,len(residual)-1):
            changed=bytearray(residual);changed[i]^=1;changed=bytes(changed)
            with self.assertRaises(ValueError):certify(name,cols,1,changed,sha256(changed).hexdigest(),links,crc32c)
