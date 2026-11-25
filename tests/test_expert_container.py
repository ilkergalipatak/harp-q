import tempfile
import unittest
from pathlib import Path
import numpy as np

from harpq.chunk_container import ChunkedContainerReader, write_chunked_container, write_matrix_subset
from harpq.quantization import quantize_progressive


class ExpertSubsetTests(unittest.TestCase):
    def test_missing_residual_never_publishes_an_incomplete_offline_subset(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);q=quantize_progressive(np.ones((2,3),dtype='f4'))
            write_chunked_container(root/'src',{'a':q})
            (root/'src/refine-2.pack').unlink()
            with ChunkedContainerReader(root/'src') as src:
                from harpq.chunk_runtime import ChunkReadError
                with self.assertRaises(ChunkReadError):write_matrix_subset(root/'partial',src,['a'])
            self.assertFalse((root/'partial/manifest.json').exists())

    def test_independent_package_preserves_geometry_records_dependencies_and_every_byte(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            q=quantize_progressive(np.random.default_rng(41).normal(size=(129,129)).astype('f4'))
            write_chunked_container(root/'all',{'a':q,'b':q},max_packet_bytes=8192,
                                    metadata={'source':1},matrix_metadata={'b':{'expert':2}})
            with ChunkedContainerReader(root/'all') as src:
                data=write_matrix_subset(root/'one',src,['b'])
                with ChunkedContainerReader(root/'one') as dst:
                    self.assertEqual(set(dst.layouts),{'b'})
                    self.assertEqual(dst.layout('b'),src.layout('b'))
                    self.assertEqual(data['metadata'],{'source':1})
                    original={r.packet_id:r.to_dict() for r in src.records}
                    for r in dst.records:
                        v=original[r.packet_id].copy();v['offset']=r.offset
                        self.assertEqual(r.to_dict(),v)
                        i=r.metadata['chunk_index']
                        self.assertEqual(dst.read_chunk('b',r.stage,i),src.read_chunk('b',r.stage,i))
                for bad in ([],['unknown'],['a','a']):
                    with self.assertRaises(ValueError): write_matrix_subset(root/'bad',src,bad)
                with self.assertRaises(FileExistsError): write_matrix_subset(root/'one',src,['a'])
