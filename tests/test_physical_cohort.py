import math
import unittest
import numpy as np


class PhysicalCohortTests(unittest.TestCase):
    def test_mechanism_reference_is_zero_not_the_external_one_percent_margin(self):
        from harpq.physical_cohort import selection_gain
        z=selection_gain(np.full(64,.001),[1.1,1.0,.9,.8],[1.,1.,1.,1.])
        self.assertFalse(z['below_zero_if_faithful'])
        self.assertEqual(z['physical_window_wins'],2)
        self.assertAlmostEqual(z['physical_point_pct'],100*math.expm1(-.05))
        self.assertTrue(selection_gain(np.full(64,-.01),[1]*4,[1]*4)['below_zero_if_faithful'])
        with self.assertRaises(ValueError):selection_gain(np.zeros(64),[1]*3,[1]*4)

    def test_bad_tail_share_uses_gross_excess_and_does_not_remove_losses(self):
        from harpq.physical_cohort import token_detail
        v=np.zeros(256);v[:7]=[10,5,4,3,2,1,-40];same=np.ones(256,dtype=bool);same[0]=False
        r=token_detail(v,same)
        self.assertEqual([r[k] for k in ('wins','ties','losses','top1_agree')],[1,249,6,255])
        self.assertAlmostEqual(r['worst_five_share'],24/25)
        self.assertEqual(r['mean_delta_nll'],-15/256)
        self.assertIsNone(token_detail(-abs(v),same)['worst_five_share'])
        with self.assertRaises(ValueError):token_detail(v[:64],same[:64])

    def test_pilot_never_returns_a_quality_verdict_or_silently_drops_a_failure(self):
        from harpq.physical_cohort import pilot_summary
        four=[[1.01,1.00999,1.0]]*4
        v=pilot_summary(four)
        self.assertEqual((v['windows'],v['targets'],v['faithful']),(4,256,True))
        self.assertAlmostEqual(v['relative_ppl_pct'],100*math.expm1(.01))
        self.assertNotIn('upper95',v)
        self.assertFalse(pilot_summary([*four[:3],[1.0102,1.01,1.0]])['faithful'])
        for bad in (four[:3],[*four[:3],[np.nan,1,1]],[*four[:3],[1,-1,1]]):
            with self.assertRaises(ValueError):pilot_summary(bad)

    def test_outcome_blind_strata_and_physical_budget(self):
        from harpq.physical_cohort import draw, jobs, bill
        for k in ('wiki','play'):
            rows=draw(k)
            self.assertEqual(len(set(rows)),64)
            self.assertEqual([i//16 for i in rows],list(np.repeat(range(32),2)))
            self.assertFalse(set(rows)&{0,64,192,320,448})
            self.assertEqual({(g,i) for g,key,i in jobs() if key==k},
                             {(g,rows[j]) for g in (2,4) for j in (0,16,32,48)})
        self.assertNotEqual(draw('wiki'),draw('play'))
        self.assertEqual(len(jobs()),16)
        self.assertEqual(bill(16),[141952024576,140131696640])
        self.assertEqual(bill(256),[2271232393216,2242107146240])
        with self.assertRaises(ValueError):draw('unknown')

    def test_quantile_envelope_is_sharp_and_guard_is_not_a_physical_claim(self):
        from harpq.physical_cohort import forecast
        for gap,verdict in [(0,'within_if_faithful'),(.00995,'indeterminate'),(.011,'incompatible')]:
            v=forecast(np.full(64,gap))
            self.assertEqual(v['decision'],verdict)
            self.assertAlmostEqual(v['physical_upper_nll_range'][0],gap-.0001)
            self.assertAlmostEqual(v['physical_upper_nll_range'][1],gap+.0001)
            self.assertAlmostEqual(v['dense_point_pct'],100*math.expm1(gap))
        x=np.linspace(-.03,.04,64)
        upper=forecast(x)['dense_upper_nll']
        self.assertGreater(upper,x.mean())
        self.assertAlmostEqual(forecast(x+.0001)['dense_upper_nll'],upper+.0001)
        for bad in (x[:62],x.reshape(32,2),np.full(64,np.nan)):
            with self.assertRaises(ValueError):forecast(bad)

    def test_panel_authentication_checks_content_not_just_row_numbers(self):
        from harpq.physical_cohort import identities,draw
        p={k:np.arange(512*65,dtype='i8').reshape(512,65)%32000 for k in ('wiki','play')}
        p['play']=31999-p['play']
        self.assertEqual(len(identities(p)['wiki']),64)
        p['play'][draw('play')[0],:64]=p['wiki'][0,:64]
        with self.assertRaises(ValueError):identities(p)

    def test_only_the_registered_slice_can_reach_worker_stdin(self):
        from harpq.physical_cohort import input_view,jobs,draw
        panels={k:np.arange(512*65,dtype='i8').reshape(512,65)%32000 for k in ('wiki','play')}
        g,k,i=jobs()[0]
        self.assertEqual(input_view(panels,g,k,i),panels[k][i,:64].tolist())
        self.assertEqual(len(input_view(panels,g,k,i)),64)
        for cell in [(8,k,i),(g,k,draw(k)[1]),(g,k,0),(g,'other',i)]:
            with self.assertRaises(ValueError):input_view(panels,*cell)
