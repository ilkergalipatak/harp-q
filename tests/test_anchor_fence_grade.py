import unittest
from harpq.anchor_fence_grade import design,decision,upload_sequence,copy_summary


class TransferGate(unittest.TestCase):
    def test_copy_control_rejects_reordered_trace_or_missing_guard_even_at_equal_bytes(self):
        seq=[13,5,13];runs=[dict(queued=m,wall_ns=310,stream_ms=.0003)
                             for m in (False,True,True,False,False,True)]
        data=dict(sequence=seq,guards=[5,13],histogram={'5':1,'13':2},trials=runs,warmup_per_mode=1)
        self.assertEqual(copy_summary(data,seq)['queued']['gb_s'],.1)
        for bad in (dict(sequence=[13,13,5]),dict(guards=[13]),dict(trials=runs[:-1])):
            with self.assertRaises(ValueError):copy_summary(data|bad,seq)

    def test_isolated_copy_replay_keeps_order_and_skips_only_gpu_hits(self):
        idx={n:dict(shape=[128,256],size=[12288]*4) for n in 'abc'}
        plan={'a':4,'b':2,'c':1};slots={'a':('gpu',0,33280),'b':('ram',0,16896)}
        self.assertEqual(upload_sequence(idx,plan,slots,'cab'),[8704,16896])
        with self.assertRaises(ValueError):upload_sequence(idx,plan,slots,'abb')

    def test_screen_and_reverse_order_are_not_interchangeable(self):
        rows={key:{'block':([100]*3,200),'fence':([95]*3,210)} for key,_ in design()}
        first={k:v for k,v in rows.items() if k[0]==0}
        self.assertEqual(decision(first)['verdict'],'repeat required')
        self.assertEqual(decision(rows)['verdict'],'passed')
        self.assertTrue(all(dict(design())[1,g,p]==dict(design())[0,g,p][::-1] for _,g,p in first))
        first[0,2,1]={'block':([100]*3,200),'fence':([96]*3,190)}
        self.assertEqual(decision(first)['verdict'],'screen failed')
        with self.assertRaises(ValueError):decision(rows | first)
        del first[0,2,0]
        with self.assertRaises(ValueError):decision(first)
        rows[1,4,1]={'block':([100]*3,200),'fence':([90]*3,211)}
        self.assertEqual(decision(rows)['verdict'],'repeat failed')
