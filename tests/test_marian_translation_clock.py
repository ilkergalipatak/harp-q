import unittest
from harpq.marian_translation_clock import schedule, intervals, endpoints, check_visit


class TranslationClock(unittest.TestCase):
    def test_counterbalances_model_and_uses_canonical_warmups(self):
        self.assertEqual([schedule(i,3) for i in range(4)],[
            ('resident',[0,1,0,1,2]),('stream',[0,1,0,1,2]),
            ('stream',[0,1,2,1,0]),('resident',[0,1,2,1,0])])
        for bad in (-1,4,True):
            with self.assertRaises(ValueError):schedule(bad,256)

    def test_clock_charges_source_to_first_id_and_no_receipt_tail(self):
        self.assertEqual(intervals(10,[50,60,82],3),(72,40,[10,22]))
        for stamps,n in [([],0),([11],2),([12,11],2),([10],1)]:
            with self.assertRaises(ValueError):intervals(10,stamps,n)

    def test_bootstrap_keeps_documents_and_separates_continuations(self):
        r=[(40,10,[30]),(30,10,[10,10])]
        s=[(50,20,[30]),(40,20,[10,10])]
        z=endpoints([r,r],[s,s],['a','b'])
        self.assertEqual(z['ttft']['round_ratios'],[2.,2.])
        self.assertEqual(z['ttft']['classification'],'slower')
        self.assertEqual(z['continuation']['classification'],'inconclusive')
        self.assertEqual(z['continuation']['stream']['samples'],6)

    def test_time_is_rejected_if_the_worker_did_different_work(self):
        gold=dict(ids=[3,0],capped=False,bands='01',sources='00',ranges_sha='h',file_h2d=[40,32])
        flow=dict(encode=[[0,40,32]],decode=[])
        row=dict(gold,id='a',begin=100,emissions=[110,140],blocks=flow['encode'],target_reads=[],guest=80)
        self.assertEqual(check_visit(row,gold,flow,'a',90,200),(40,10,[30]))
        for bad in [dict(ids=[4,0]),dict(guest=79),dict(blocks=[]),dict(target_reads=flow['encode']),
                    dict(begin=88),dict(emissions=[110,210]),dict(ranges_sha='wrong'),dict(id='b')]:
            with self.assertRaises(ValueError):check_visit({**row,**bad},gold,flow,'a',90,200)
