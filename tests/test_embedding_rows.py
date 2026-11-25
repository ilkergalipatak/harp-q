import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from harpq.embedding_rows import RowStore, seal_rows, generator_rows


class EmbeddingRowsTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        p=Path(tmp.name);self.file=p/'embedding';self.index=p/'rows.idx'
        self.payload=bytes(range(48))
        h=json.dumps({'model.embed_tokens.weight':{'shape':[4,3],'dtype':'F32','data_offsets':[0,48]}}).encode()
        self.file.write_bytes(struct.pack('<Q',len(h))+h+self.payload)
        self.source=hashlib.sha256(self.file.read_bytes()).hexdigest()
        self.pin=seal_rows(self.file,self.index,self.source,(4,3))

    def store(self):
        return RowStore(self.file,self.index,self.pin,self.source,(4,3))

    def test_order_duplicates_and_no_eager_payload(self):
        with self.store() as s:
            self.assertEqual(s.payload_bytes,0)
            self.assertEqual(s.gather([3,1,3]),self.payload[36:]+self.payload[12:24]+self.payload[36:])
            self.assertEqual(s.payload_bytes,24)
            for bad in ([],[4],[-1],[True],[0,4],[0]*65):
                with self.assertRaises(ValueError):s.gather(bad)
            self.assertEqual(s.payload_bytes,24)

    def test_only_requested_corrupt_row_rejected(self):
        with self.file.open('r+b') as f:f.seek(-1,2);f.write(b'!')
        with self.store() as s:
            self.assertEqual(s.gather([0]),self.payload[:12])
            with self.assertRaisesRegex(ValueError,'row integrity'):s.gather([0,3])

    def test_reject_foreign_source_geometry_table_and_stale_seal(self):
        for source,shape in [('f'*64,(4,3)),(self.source,(3,4))]:
            with self.assertRaises(ValueError):RowStore(self.file,self.index,self.pin,source,shape)
        with self.assertRaises(ValueError):seal_rows(self.file,self.index.with_suffix('.bad'),'f'*64,(4,3))
        self.assertFalse(self.index.with_suffix('.bad').exists())
        with self.index.open('ab') as f:f.write(b'x')
        with self.assertRaises(ValueError):self.store()

    def test_generator_is_opt_in_and_rejects_unverified_model_or_cohort(self):
        with generator_rows(None,'tiny',True,self.file.parent) as s:self.assertIsNone(s)
        for model,cohort in [('tiny',False),('mistral-repaired',True),('unknown',False)]:
            with self.assertRaisesRegex(ValueError,'single-request'):
                generator_rows(self.index,model,cohort,self.file.parent)
        with self.assertRaisesRegex(ValueError,'size or SHA'):
            generator_rows(self.index,'mistral-repaired',False,self.file.parent)
        with self.assertRaisesRegex(ValueError,'draft'):
            generator_rows(self.index,'mistral-repaired',False,self.file.parent,read_limit=4<<30,verify=True)
        with self.assertRaisesRegex(ValueError,'size or SHA'):
            generator_rows(self.index,'mistral-repaired',False,self.file.parent,read_limit=4<<30)
