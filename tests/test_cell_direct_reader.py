from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import numpy as np
from harpq.anchor_packets import frame
from harpq.mistral_cells import encode


class CellDirect(unittest.TestCase):
    def test_gap_is_not_skipped_and_legacy_identity_cannot_be_substituted(self):
        from harpq.mistral_cell_reader import CellReader
        from harpq.mistral_cell_pack import wire_name
        logical='model.layers.1.mlp.down_proj';physical=wire_name(logical)
        parts=encode(np.ones((128,128),'f4'));parent=bytes(32);meta=dict(shape=[128,128],sha=[],size=[])
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            for i,body in enumerate(parts):
                blob=frame(physical,0,128,i,parent,body);parent=sha256(blob).digest()
                meta['sha'].append(parent.hex());meta['size'].append(len(blob))
                if i!=1:(d/f'{physical}.{i}').write_bytes(blob)
            r=CellReader(d,{logical:meta},direct=False);out=np.empty(r.max_payload,'u1')
            self.assertEqual(r.load(logical,4,out),(1,meta['size'][0],len(parts[0])))
            self.assertEqual(out[:len(parts[0])].tobytes(),parts[0])
            forged=frame(logical,0,128,0,bytes(32),parts[0]);(d/f'{physical}.0').write_bytes(forged)
            meta['sha'][0]=sha256(forged).hexdigest()
            with self.assertRaises(ValueError):r.load(logical,4,out)
            with self.assertRaises(ValueError):CellReader(d,{'../escape':meta},direct=False)
