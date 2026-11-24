import tempfile
import unittest
from pathlib import Path
import numpy as np
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.quantization import quantize_progressive
from harpq.streamed_assets import merge_containers


class StreamedAssetsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        matrix = quantize_progressive(np.arange(130, dtype=np.float32).reshape(1, 130))
        self.sources = {}
        for name in ('b', 'a'):
            path = self.root / name
            write_chunked_container(path, {name: matrix}, metadata={'origin': name})
            self.sources[name] = path

    def test_merge_keeps_all_records_and_payloads_except_offsets(self):
        out = self.root / 'merged'
        merge_containers(self.sources, out)
        with ChunkedContainerReader(out) as merged:
            self.assertEqual(merged.manifest['metadata']['source_metadata']['b'], {'origin':'b'})
            self.assertEqual(len(merged.records), 8)
            for name, path in self.sources.items():
                with ChunkedContainerReader(path) as src:
                    for a in src.records:
                        b, = [r for r in merged.records if r.packet_id == a.packet_id]
                        self.assertEqual(a.to_dict() | {'offset': b.offset}, b.to_dict())
                        self.assertEqual(src.read_chunk(name,a.stage,0), merged.read_chunk(name,a.stage,0))

    def test_incomplete_sources_do_not_publish(self):
        (self.sources['a'] / 'refine-1.pack').unlink()
        out = self.root / 'incomplete'
        with self.assertRaises(Exception):
            merge_containers(self.sources, out)
        self.assertFalse((out/'manifest.json').exists())
