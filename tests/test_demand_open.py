import hashlib
from pathlib import Path
import tempfile
import unittest
import numpy as np
from harpq.chunk_container import ChunkContainerError,ChunkedContainerReader,write_chunked_container
from harpq.chunk_runtime import ChunkReadError
from harpq.quantization import quantize_progressive


class DemandOpenTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)/'model'
        w=np.arange(128*128,dtype='f4').reshape(128,128)/32768
        write_chunked_container(self.root,{'w':quantize_progressive(w,group_size=128)})

    def seal(self):
        with ChunkedContainerReader(self.root) as r:
            h=hashlib.sha256((self.root/'manifest.json').read_bytes()).hexdigest()
            table=r.build_demand_table(h)
        (self.root/'demand.sha256').write_bytes(table)
        return hashlib.sha256(table).hexdigest()

    def test_corrupt_unused_residual_padding_is_deferred_but_not_ignored(self):
        key=self.seal();p=self.root/'refine-3.pack';data=p.read_bytes();p.write_bytes(data[:-1]+b'!')
        with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root)
        with ChunkedContainerReader(self.root,trusted_demand_sha256=key) as r:
            for s in range(3):self.assertTrue(r.read_chunk('w',s,0))
            with self.assertRaises(ChunkReadError):r.read_chunk('w',3,0)

    def test_bad_anchor_manifest_or_base_never_yields_weights(self):
        key=self.seal()
        for bad in ('',key[:-1], '0'*64):
            with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root,trusted_demand_sha256=bad)
        m=self.root/'manifest.json';old=m.read_bytes();m.write_bytes(old+b' ')
        with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root,trusted_demand_sha256=key)
        m.write_bytes(old);(self.root/'base.pack').unlink()
        with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root,trusted_demand_sha256=key)

    def test_each_table_slot_is_bound_to_the_index_ordinal_and_full_physical_bytes(self):
        key=self.seal();table=(self.root/'demand.sha256').read_bytes()
        with ChunkedContainerReader(self.root,trusted_demand_sha256=key) as r:
            for j,rec in enumerate(r.records):
                raw=(self.root/rec.pack_name).read_bytes()[rec.offset:rec.offset+(rec.length+4095)//4096*4096]
                self.assertEqual(table[44+32*j:76+32*j],hashlib.sha256(raw).digest())
            with self.assertRaises(ValueError):r.build_demand_table('0'*64)

    def test_truncated_table_swapped_slots_and_short_pack_are_not_admitted(self):
        key=self.seal()
        side=self.root/'demand.sha256';original=side.read_bytes()
        # Even a correctly sized table of individually valid leaves cannot be reordered.
        for data in (original[:-1], original[:44]+original[76:108]+original[44:76]+original[108:]):
            side.write_bytes(data)
            with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root,trusted_demand_sha256=key)
        side.write_bytes(original)
        with (self.root/'base.pack').open('r+b') as f:f.truncate(4096)
        with self.assertRaises(ChunkContainerError):ChunkedContainerReader(self.root,trusted_demand_sha256=key)

    def test_absent_optional_does_not_require_reading_or_verifying_its_children(self):
        key=self.seal();(self.root/'refine-1.pack').unlink()
        with ChunkedContainerReader(self.root,trusted_demand_sha256=key) as r:
            self.assertTrue(r.read_chunk('w',0,0))
            self.assertFalse(any(r.available('w',s,0) for s in range(1,4)))
