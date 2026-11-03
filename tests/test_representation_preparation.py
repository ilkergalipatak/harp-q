from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_representation import prepare_matrix, require_complete, freeze_prepared, write_json
from evaluate_representation import evaluate_matrix
from harpq.calibration import quantize_calibrated
from harpq.representation_diagnostic import fit_pair
from harpq.representation_artifacts import read_pair, read_prepared
from harpq.representation_protocol import matrix_names, make_protocol
from harpq.representation_summary import summarize
from harpq.integrity import sha256_file
from harpq.w4_artifacts import snapshot_files, verify_files
from harpq.w4_protocol import SEEDS


class RepresentationPreparationTests(unittest.TestCase):
    def fixture(self):
        w = np.random.default_rng(16).normal(0,.1,(2,129)).astype(np.float32)
        moment = np.linspace(.1,2,129)
        controls = {name:w.astype(np.float16) for name in ('rtn4','grid_rtn4','gptq4')}
        original = quantize_calibrated(w,input_second_moment=moment)
        return w,moment,controls,original

    def test_one_matrix_freezes_all_conditions_without_probe_or_model_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = prepare_matrix(Path(tmp),0,matrix_names()[0],*self.fixture(),
                                   source='a'*40,protocol_hash='b'*64)
            self.assertEqual(set(entry['pairs']),{'A05','A10','S05','S10'})
            self.assertIs(entry['a05_exact_parity'],True)
            self.assertNotIn('probe_error',entry)
            for condition,pair in entry['pairs'].items():
                loaded = read_pair(Path(tmp)/pair['folder'],expected_sha256=pair['metadata_sha256'],
                                   matrix=entry['name'],condition=condition,provenance=entry['provenance'])
                self.assertEqual(loaded.original_shape,(2,129))
            with np.load(Path(tmp)/entry['reference_file'],allow_pickle=False) as data:
                self.assertEqual(set(data.files),{'weights','m2','rtn4','grid_rtn4','gptq4'})
                for name in ('rtn4','grid_rtn4','gptq4'):
                    self.assertEqual(data[name].dtype,np.float16)
            self.assertFalse((Path(tmp)/'catalog.json').exists())
            rows,traces = evaluate_matrix(Path(tmp),entry,np.ones((256,129),np.float32))
            self.assertEqual(len(rows),11)
            self.assertEqual(len(traces),4)
            self.assertEqual({r['condition'] for r in rows},
                             {'A05','A10','S05','S10','rtn4','grid_rtn4','gptq4'})
            self.assertEqual([r['decode_dtype'] for r in rows],['float32']*8+['float16']*3)
            for invalid in (np.ones((255,129),np.float32),np.ones((256,129),np.float64)):
                with self.assertRaises(ValueError):
                    evaluate_matrix(Path(tmp),entry,invalid)

    def test_control_mismatch_aborts_before_publishing_completion(self):
        w,moment,controls,original = self.fixture()
        wrong = fit_pair(w*0,'A05',input_second_moment=moment)
        with tempfile.TemporaryDirectory() as tmp, patch('prepare_representation.fit_pair',return_value=wrong):
            with self.assertRaisesRegex(ValueError,'A05'):
                prepare_matrix(Path(tmp),0,matrix_names()[0],w,moment,controls,original,
                               source='a'*40,protocol_hash='b'*64)
            self.assertFalse((Path(tmp)/'catalog.json').exists())

    def test_missing_controls_and_bad_arrays_rejected(self):
        w,moment,controls,original = self.fixture()
        for bad in (dict(rtn4=w.astype(np.float16)), controls|{'gptq4':w},
                    controls|{'gptq4':np.full(w.shape,np.nan,dtype=np.float16)}):
            with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ValueError):
                prepare_matrix(Path(tmp),0,matrix_names()[0],w,moment,bad,original,
                               source='a'*40,protocol_hash='b'*64)

    def test_complete_order_required_no_partial_or_duplicate_matrix_set(self):
        entries = [dict(name=n,pairs=dict.fromkeys(('A05','A10','S05','S10')),
                        a05_exact_parity=True) for n in matrix_names()]
        require_complete(entries)
        for bad in (entries[:-1],entries[::-1],entries+[entries[0]],
                    [entries[0]|{'a05_exact_parity':False}]+entries[1:],
                    [entries[0]|{'pairs':{'A05':None}}]+entries[1:]):
            with self.assertRaises(ValueError):
                require_complete(bad)

    def test_no_completion_catalog_for_missing_or_changed_payloads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                freeze_prepared(root,[],{})
            self.assertFalse((root/'catalog.json').exists())
            # A complete-looking list cannot publish without real files and protocol.
            entries = [dict(name=n,pairs=dict.fromkeys(('A05','A10','S05','S10')),
                            a05_exact_parity=True) for n in matrix_names()]
            with self.assertRaises((ValueError,OSError)):
                freeze_prepared(root,entries,{})
            self.assertFalse((root/'catalog.json').exists())

    def test_full_tiny_freeze_rechecks_every_payload_before_publication(self):
        tokens = np.arange(800*512)
        blocks = {str(seed):np.sort(np.random.Generator(np.random.PCG64(seed)).choice(
            np.arange(4,800),128,replace=False)).tolist() for seed in SEEDS}
        identity = dict(source_commit='a'*40,b1_protocol_sha256='b'*64,b1_artifacts_sha256='c'*64,
                        train_sha256='d'*64,model_revision='e'*40,dataset_revision='f'*40)
        protocol,windows = make_protocol(tokens,blocks,identity)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/'prepared'; root.mkdir()
            model = Path(tmp)/'model'; model.mkdir()
            write_json(model/'config.json',{})
            model_snapshot = snapshot_files(model,['config.json'])
            write_json(root/'protocol.json',protocol)
            np.savez(root/'probe-tokens.npz',probe=windows)
            w,m2 = np.zeros((1,2),np.float32),np.ones(2,np.float64)
            control = quantize_calibrated(w,input_second_moment=m2)
            refs = {name:w.astype(np.float16) for name in ('rtn4','grid_rtn4','gptq4')}
            entries = [prepare_matrix(root,i,name,w,m2,refs,control,source='a'*40,
                                      protocol_hash=sha256_file(root/'protocol.json'))
                       for i,name in enumerate(matrix_names())]
            payload = root/entries[-1]['reference_file']
            original = payload.read_bytes()
            payload.write_bytes(original+b'corrupt')
            with self.assertRaisesRegex(ValueError,'reference'):
                freeze_prepared(root,entries,model_snapshot)
            self.assertFalse((root/'catalog.json').exists())
            payload.write_bytes(original)
            catalog = freeze_prepared(root,entries,model_snapshot)
            self.assertEqual(len(catalog['matrices']),21)
            self.assertEqual(len(catalog['snapshot']['files']),191)
            verify_files(catalog['snapshot'])
            digest = sha256_file(root/'catalog.json')
            loaded,frozen = read_prepared(root/'catalog.json',digest)
            self.assertEqual(loaded,catalog)
            self.assertEqual(frozen,protocol)
            self.assertEqual(read_prepared(root/'catalog.json',digest,verify_payloads=False)[0],catalog)
            rows,traces = [],[]
            for entry in entries:
                values,objectives = evaluate_matrix(root,entry,np.ones((256,2),np.float32))
                rows.extend(values); traces.extend(objectives)
            inputs = [dict(name=n,sha256='e'*64) for n in matrix_names()]
            results = dict(schema='harpq-representation-results-v1',backend='numpy_fp64_local',
                source_commit='a'*40,prepared_sha256=digest,protocol_sha256=catalog['protocol_sha256'],
                collection_sha256='f'*64,inputs=inputs,rows=rows,fit_traces=traces)
            summary = summarize(catalog,dict(entries=inputs),results,prepared_hash=digest,probe_hash='f'*64)
            self.assertEqual(summary['decision'],'UNAVAILABLE')  # All original weights are zero.
            self.assertEqual(summary['row_counts']['total'],231)
            payload.write_bytes(original+b'corrupt')
            with self.assertRaises(ValueError):
                read_prepared(root/'catalog.json',digest)
            with self.assertRaises(ValueError):
                read_prepared(root/'catalog.json','0'*64,verify_payloads=False)


if __name__ == '__main__':
    unittest.main()
