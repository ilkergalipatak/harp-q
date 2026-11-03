import copy
import importlib.util
import math
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('calibration_summary',
    Path(__file__).resolve().parents[1] / 'scripts' / 'summarize_calibration.py')
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def evidence():
    results = {}
    for condition,ppl in zip(summary.CONDITIONS,(10,20,11,16,100,18,12,10.4)):
        nll = math.log(ppl)
        quality = dict(target_tokens=4096,nll_sum=nll*4096,mean_nll=nll,
                       perplexity=ppl,window_nll_sum_count=[[nll*512,512]]*8)
        results[condition] = dict(condition=condition,source_commit='abc',
            collection_sha256='collection',tokens_sha256='tokens',settings={'batch':1},
            native_harpq_execution=False,ssd_bytes_per_token=None,h2d_bytes_per_token=None,
            model_parameter_bytes=2200096768,
            quality={split:copy.deepcopy(quality) for split in ('validation','fresh_test')})
    return results


class CalibrationSummaryTest(unittest.TestCase):
    def test_both_splits_and_high_prefix_required(self):
        result = summary.summarize(evidence())
        self.assertTrue(result['quality_gate_pass'])
        self.assertAlmostEqual(result['splits']['fresh_test']['diag2_relative_improvement'], .1)
        bad = evidence()
        bad['diag2']['quality']['fresh_test'] = copy.deepcopy(bad['legacy2']['quality']['fresh_test'])
        self.assertFalse(summary.summarize(bad)['quality_gate_pass'])
        bad = evidence()
        bad['diag4']['quality'] = copy.deepcopy(bad['diag3']['quality'])
        self.assertFalse(summary.summarize(bad)['quality_gate_pass'])

    def test_incomplete_or_unpaired_evidence_rejected(self):
        bad = evidence()
        del bad['diag1']
        with self.assertRaises(ValueError):
            summary.summarize(bad)
        for field,value in (('tokens_sha256','different'),('collection_sha256','different'),
                            ('model_parameter_bytes',1),('native_harpq_execution',True),
                            ('ssd_bytes_per_token',0)):
            bad = evidence()
            bad['diag2'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summary.summarize(bad)

    def test_corrupt_nll_and_omitted_window_rejected(self):
        for field,value in (('perplexity',18.01),('target_tokens',4000),
                            ('window_nll_sum_count',[[1,512]]*7),('nll_sum',float('nan'))):
            bad = evidence()
            bad['diag2']['quality']['validation'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                summary.summarize(bad)
