import copy
import unittest

import numpy as np

from harpq.paired_decode_clock import summarize


def fixture():
    rows = []
    for r in range(4):
        for arm in (("static","harp") if r%2==0 else ("harp","static")):
            steps = []
            for j in range(9):
                size = (1568 if arm=="static" else 1596) << 20
                ns = (200 if j==0 else j)*1_000_000*(1 if arm=="static" else 2)
                steps.append(dict(step=j, ns=ns, payload=size, guest=size,
                                  kv=262144*(16+j), lz_err=0., target_err=0.))
            rows.append(dict(arm=arm,row=r,warm=False,common=13934542848,
                             peak=15<<30,scope="run-test.scope",steps=steps))
    return rows


class PairedClock(unittest.TestCase):
    def test_decodes_do_not_include_prompt_latency(self):
        out=summarize(fixture())
        self.assertEqual(out["static"]["ttft_median_ms"],200.)
        self.assertEqual(out["static"]["decode_median_ms"],4.5)
        self.assertEqual(out["static"]["decode_p95_ms"],8.)
        self.assertEqual(out["harp_relative_pct"]["decode_median_ms"],100.)

    def test_rejects_wrong_scope_order_budget_cache_or_cost(self):
        def check(edit):
            rows=copy.deepcopy(fixture())
            edit(rows)
            with self.assertRaises(ValueError):
                summarize(rows)
        check(lambda r:r.reverse())
        for k,v in (("scope","other"),("peak",17<<30),("common",169),("warm",True)):
            check(lambda r:r[1].update({k:v}))
        for k,v in (("guest",0),("kv",1),("ns",0),("target_err",np.nan)):
            check(lambda r:r[0]["steps"][1].update({k:v}))

    def test_accepts_early_eos_but_never_silent_truncation_or_bad_logits(self):
        from harpq.paired_decode_clock import check_generation
        steps = [{"step":0,"ns":12,"guest":1568<<20,"price":1568<<20,"kv":16*262144}]
        run = dict(steps=steps,eos=True,max_error=.001)
        check_generation(run,"static",warm=False)
        with self.assertRaises(ValueError):
            check_generation({**run,"eos":False},"static",warm=False)
        with self.assertRaises(ValueError):
            check_generation({**run,"max_error":.005},"static",warm=False)
