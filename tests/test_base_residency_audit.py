from pathlib import Path
import runpy
import unittest


class ResidencyAccountingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        audit = Path(__file__).resolve().parents[1] / 'scripts/audit_base_residency.py'
        cls.module = runpy.run_path(str(audit))
        cls.check = staticmethod(cls.module['check_steps'])

    def steps(self):
        counts = dict(requests=23552, chunks=23552, status_d2h=95104, gpu_evictions=0, ram_evictions=0)
        warm = dict(counts, gpu_hits=1024, ram_hits=1024, ssd_physical=3292528640,
                    ssd_logical=3209072640, weight_h2d=3440828416)
        cold = dict(counts, gpu_hits=0, ram_hits=0, ssd_physical=3795845120,
                    ssd_logical=3708235776, weight_h2d=3708235776)
        return [dict(counts=dict(warm if i else cold), calls=224, prefix=2,
                     kv_bytes=(i+1)*262144) for i in range(7)]

    def test_no_prefill_credit_or_dropped_kv(self):
        self.check('s', self.steps())
        for i,field in [(0,'gpu_hits'), (1,'weight_h2d'), (2,'ssd_logical'),
                        (3,'ram_hits'), (4,'gpu_evictions'), (5,'status_d2h')]:
            run = self.steps()
            run[i]['counts'][field] += 1
            with self.assertRaises(ValueError):
                self.check('s', run)
        run = self.steps()
        run[-1]['kv_bytes'] -= 262144
        with self.assertRaises(ValueError):
            self.check('s', run)

    def test_zero_budget_cannot_have_hits(self):
        with self.assertRaises(ValueError):
            self.check('z', self.steps())

    def test_metrics_compare_same_round_and_do_not_hide_reversals(self):
        def arm(mib, times):
            return dict(warm=[dict(ssd_physical=mib, weight_h2d=mib)]*6,
                        timings=[dict(median_itl_s=t) for t in times])
        result = self.module['score']({'d':arm(100,[10,20,10]),'z':arm(100,[9,8,7]),
                                       's':arm(87,[8,18,12])})
        self.assertTrue(result['equal_budget_traffic_gate'])
        self.assertEqual(result['ssd_reduction_pct'],[13.0]*6)
        self.assertEqual(result['vs_d']['itl_reduction_pct'],[20.0,10.0,-20.0])
        self.assertFalse(result['vs_d']['faster_every_round'])

    def test_traffic_gate_must_pass_each_warm_forward(self):
        d = dict(warm=[dict(ssd_physical=100, weight_h2d=50)]*6,timings=[])
        s = dict(warm=[dict(ssd_physical=89, weight_h2d=45)]*5 +
                      [dict(ssd_physical=91, weight_h2d=45)],timings=[])
        self.assertFalse(self.module['score']({'d':d,'z':d,'s':s})['equal_budget_traffic_gate'])
