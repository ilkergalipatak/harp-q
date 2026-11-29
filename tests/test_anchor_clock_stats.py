import unittest
import numpy as np
from harpq.anchor_clock_stats import cluster_ratios,_metrics


def samples():
    return {arm:[[dict(ttft_ns=t,decode_ns=[d]*(1+i%3)) for _ in range(3)]
                 for i in range(32)] for arm,t,d in [('harp',104,89),('q4',100,100)]}


class ClockStats(unittest.TestCase):
    def test_weighted_percentiles_match_literal_request_duplication(self):
        rows=samples()['harp']
        for i,row in enumerate(rows):
            for j,s in enumerate(row):
                s['decode_ns']=[i*20+j+1+k for k in range(1+(i+j)%5)]
        weights=np.ones((2,32),dtype='i8');weights[1,::2]=2;weights[1,1::2]=0
        metrics=_metrics(rows,weights)
        for b,w in enumerate(weights):
            expanded=[t for row,n in zip(rows,w) for _ in range(n) for s in row for t in s['decode_ns']]
            for k,p in [('p50',.5),('p95',.95)]:
                self.assertAlmostEqual(metrics[k][b],np.quantile(expanded,p))
    def test_fixed_ratios_do_not_widen_and_tail_gate_can_veto_mean(self):
        x=samples();r=cluster_ratios(x)
        self.assertTrue(r['numeric_thresholds_met'])
        self.assertAlmostEqual(r['upper95']['mean'],.89)
        self.assertAlmostEqual(r['point']['p50'],.89)
        for row in x['harp']:
            for sample in row:sample['ttft_ns']=106
        self.assertFalse(cluster_ratios(x)['numeric_thresholds_met'])

    def test_missing_repeat_or_unobservable_warm_component_is_not_a_pass(self):
        x=samples();x['harp'][0].pop()
        with self.assertRaises(ValueError):cluster_ratios(x)
        x=samples()
        for s in x['harp'][0]:s['decode_ns']=[]
        with self.assertRaises(ValueError):cluster_ratios(x)
