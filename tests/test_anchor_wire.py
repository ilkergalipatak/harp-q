import unittest
from collections import Counter
from harpq.anchor_wire import decode_request,encode_request,score_events
from harpq.anchor_wire import paired_design


class AnchorWire(unittest.TestCase):
    def test_full_design_is_paired_and_balanced_within_each_panel_budget_mode_repeat(self):
        pairs=paired_design()
        self.assertEqual(len(pairs),768)
        self.assertEqual(len(set((p,g,m,r,i) for p,g,m,r,i,_ in pairs)),768)
        self.assertTrue(all(r in range(0,64,2) and i in range(3) and a in (('q4','harp'),('harp','q4'))
                            for p,g,m,r,i,a in pairs))
        self.assertEqual(set(Counter((p,g,m,i,a[0]) for p,g,m,r,i,a in pairs).values()),{16})
        self.assertEqual(set(Counter((p,g,m,r) for p,g,m,r,i,a in pairs).values()),{3})

    def test_mode_controls_inputs_not_the_prediction(self):
        row=list(range(10,29))
        for mode in ('own','common'):
            data=encode_request(row,4,mode)
            self.assertEqual(decode_request(data,mode),(4,row[:16],row[16:] if mode=='common' else []))
        with self.assertRaises(ValueError):decode_request(data,'own')
        with self.assertRaises(ValueError):encode_request([32000]*19,4,'common')

    def test_parent_receipt_times_are_the_endpoint_and_cold_start_counts(self):
        req=encode_request([11]*16+[31,32],3,'common')
        events=[('READY 110',120),('TOKEN 0 11 2 140',150),
                ('TOKEN 1 31 77 164',171),('TOKEN 2 32 78 178',193)]
        v=score_events(100,events,req,'common')
        self.assertEqual((v['ttft_ns'],v['decode_ns'],v['tokens']), (50,[21,22],[2,77,78]))
        for bad in [events[:-1],events[:2]+[('TOKEN 1 2 77 164',171)]+events[-1:],
                    [('READY 90',120)]+events[1:],events[:-1]+[('TOKEN 2 32 78 194',193)]]:
            with self.assertRaises(ValueError):score_events(100,bad,req,'common')

    def test_free_generation_stops_on_emitted_eos_and_common_on_reference_eos(self):
        events=[('READY 105',111),('TOKEN 0 11 2 140',150)]
        req=encode_request([11]*16,4,'own')
        self.assertEqual(score_events(100,events,req,'own')['stop'],'eos')
        with self.assertRaises(ValueError):score_events(100,events+[('TOKEN 1 2 9 152',154)],req,'own')
        events[1]=('TOKEN 0 11 9 140',150)
        with self.assertRaises(ValueError):score_events(100,events,req,'own')
        req=encode_request([11]*16+[2,45,46],4,'common')
        self.assertEqual(score_events(100,events,req,'common')['stop'],'reference_eos')

    def test_posthoc_dump_is_not_evidence_of_live_token_delivery(self):
        req=encode_request([11]*16,2,'own')
        batch=[('READY 105',111),('TOKEN 0 11 9 140',199),('TOKEN 1 9 8 151',200)]
        with self.assertRaises(ValueError):score_events(100,batch,req,'own')
