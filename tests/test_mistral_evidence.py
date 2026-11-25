import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np

from harpq.integrity import sha256_file
from harpq.mistral_spec import PROMPT_IDS
from harpq.streamed_protocol import BUDGETS


class MistralEvidenceTests(unittest.TestCase):
    audit = staticmethod(runpy.run_path(str(
        Path(__file__).resolve().parents[1] / 'scripts/audit_mistral_pilot.py'))['full'])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ('block', 'block-ref', 'block-native', 'full', 'model-ref',
                     'model-zero', 'model-bounded', 'timing-zero', 'timing-bounded'):
            (self.root / name).mkdir()
        self.put('block/receipt.json', {})
        self.put('full/receipt.json', {})
        base = dict(traffic=False, library_sha256='a' * 64, mode='reference',
                    receipt_sha256=sha256_file(self.root / 'block/receipt.json'))
        block = dict(base, full=False, calls=[7] * 4, prefixes=[1, 2, 3, 4], seed=47104)
        for d in ('block-ref', 'block-native'):
            self.put(f'{d}/report.json', block if d.endswith('ref') else dict(block, mode='stream', budget='zero'))
            np.savez(self.root / d / 'block.npz', y=np.zeros((4, 4096), 'f4'),
                     k=np.zeros((4, 1, 8, 128), 'f4'), v=np.zeros((4, 1, 8, 128), 'f4'))
        gate = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/audit_mistral_pilot.py'))['block']
        self.put('layer0-pass.json', gate(self.root))
        counts = dict(requests=23552, chunks=23552, status_d2h=4*(224+23552), gpu_hits=0, ram_hits=0,
                      ssd_logical=3708235776, weight_h2d=3708235776, ssd_physical=3795845120)
        steps = [dict(kv_bytes=(j+1)*262144, calls=224, prefix=2, counts=counts) for j in range(7)]
        model = dict(base, full=True, prompt=list(PROMPT_IDS), tokens=[1]*4, steps=steps, text='fixture')
        logits = np.zeros((7, 32000), dtype='f4')
        logits[:, 1] = 1
        self.put('model-ref/report.json', model)
        np.save(self.root / 'model-ref/logits.npy', logits)
        for budget, (gpu, ram) in BUDGETS.items():
            run = dict(model, mode='stream', budget=budget, native_memory=dict(
                gpu_reserved=gpu, ram_reserved=ram, gpu_slot=262144, host_slot=262144))
            self.put(f'model-{budget}/report.json', run)
            np.save(self.root / f'model-{budget}/logits.npy', logits)
            self.put(f'timing-{budget}/report.json', dict(run, traffic=True, intervals_s=[1]*4,
                                                         peak_allocated=1024, rss_kib=1024))

    def put(self, rel, value):
        (self.root / rel).write_text(json.dumps(value))

    def test_reject_timing_from_different_prompt(self):
        self.assertEqual(len(self.audit(self.root)), 2)
        file = 'timing-bounded/report.json'
        timing = json.loads((self.root / file).read_text())
        self.put(file, dict(timing, prompt=[1, 415, 7212, 999]))
        with self.assertRaises(ValueError):
            self.audit(self.root)

    def test_recheck_block_receipt_against_raw_evidence(self):
        self.put('block/receipt.json', {'changed': True})
        with self.assertRaises(ValueError):
            self.audit(self.root)

    def test_reject_incorrect_zero_cache_logical_bytes(self):
        for folder in ('model-zero', 'timing-zero'):
            file = folder + '/report.json'
            report = json.loads((self.root / file).read_text())
            report['steps'][0]['counts']['ssd_logical'] -= 1
            self.put(file, report)
        with self.assertRaises(ValueError):
            self.audit(self.root)
