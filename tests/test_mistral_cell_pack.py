import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
import numpy as np
from harpq.anchor_packets import encode_stripe,frame,read_matrix
from harpq.integrity import crc32c


class CellPack(unittest.TestCase):
    def test_real_frame_chain_and_legacy_base_only_fallback(self):
        from harpq.mistral_cell_pack import pack_matrix, wire_name
        from harpq.mistral_cells import decode
        n='model.layers.0.mlp.up_proj';w=np.arange(128*128,dtype='f4').reshape(128,128)/256
        old=encode_stripe(w)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);out=root/'new';out.mkdir();parent=bytes(32);meta=dict(shape=[128,128],size=[],sha=[])
            for i,body in enumerate(old):
                blob=frame(n,0,128,i,parent,body);(root/f'{n}.{i}').write_bytes(blob)
                parent=sha256(blob).digest();meta['size'].append(len(blob));meta['sha'].append(parent.hex())
            m=pack_matrix(n,root,meta,lambda row:w,out,crc32c)
            self.assertEqual(m['size'],meta['size'])
            parts=list(read_matrix(out,wire_name(n),m,4))[0][1]
            self.assertEqual(parts[:2],old[:2]);self.assertTrue(np.isfinite(decode(parts,128)).all())
            (out/f'{wire_name(n)}.1').unlink()
            self.assertEqual(list(read_matrix(out,wire_name(n),m,4))[0][1],old[:1])
            other=root/'bad';other.mkdir()
            with self.assertRaises(ValueError):pack_matrix(n,root,meta,lambda row:-w,other,crc32c)
