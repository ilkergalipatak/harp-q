import tempfile
import unittest
from pathlib import Path
import numpy as np
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.quantization import quantize_progressive
from harpq.streamed_assets import merge_containers
from harpq.streamed_protocol import CASES, PROMPTS, schedule, compare
from harpq.streamed_transfers import check_capture


class GenerationProtocolTests(unittest.TestCase):
    def test_independent_transfer_count_and_positive_control(self):
        run=dict(mode='traffic',independent_profile=True,positive_control=False,tokens=[0]*4,
                 steps=[dict(counters=dict(weight_h2d=256,status_d2h=4))])
        rows=[(1,128,2),(2,4,1),(2,8,4),(8,4,1)]
        self.assertEqual(check_capture(rows,run)['h2d_bytes'],256)
        with self.assertRaises(ValueError): check_capture(rows+[(2,1024,1)],run)
        with self.assertRaises(ValueError): check_capture(rows,run|{'positive_control':True})
        check_capture(rows+[(2,1024,1)],run|{'positive_control':True})
        with self.assertRaises(ValueError): check_capture(rows+[(12,4,1)],run)

    def test_frozen_mixed_history(self):
        self.assertEqual(len(CASES),9)
        self.assertEqual(schedule(PROMPTS[0],'mixed'),[2,2,2,4,4,4])

    def test_rejects_finite_wrong_non_argmax_logit_even_if_all_tokens_match(self):
        a=np.zeros((6,32000),dtype=np.float32)
        b=a.copy(); b[0,9000]=-1
        with self.assertRaises(ValueError): compare(a,b,[0]*4,[0]*4,PROMPTS[0])
        with self.assertRaises(ValueError): compare(a,a,[1]*4,[1]*4,PROMPTS[0])
        self.assertEqual(compare(a,a,[0]*4,[0]*4,PROMPTS[0])['max_abs'],0)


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
