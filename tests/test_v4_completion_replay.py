import unittest
from harpq.v4_completion_replay import check_role, qualifies, Ticket


class CompletionReplayTest(unittest.TestCase):
    def test_proof_is_bound_to_exact_slab_role_catalog_and_order_and_consumed_once(self):
        args=(123,456,b'name',True,(4,8))
        for i,wrong in enumerate((321,654,b'other',False,(8,4))):
            t=Ticket(args,0);changed=list(args);changed[i]=wrong
            with self.assertRaises(ValueError):t.consume(tuple(changed))
            with self.assertRaises(ValueError):t.consume(args)
        t=Ticket(args,1)
        self.assertEqual(t.consume(args),1)
        with self.assertRaises(ValueError):t.consume(args)
    def test_single_and_double_extents_get_charged_only_once(self):
        from harpq.channel_bands import LEAF
        req=[[LEAF,2*LEAF,2*LEAF],[5*LEAF,LEAF,LEAF]]
        native=[1,2,2,1,2,3*LEAF]
        check_role(req,native,req,[2,1,1],'ready')
        for bad in ([2,0,1],[3,1,1],[2,3,0]):
            with self.assertRaises(ValueError):check_role(req,native,req,bad,'ready')
        with self.assertRaises(ValueError):check_role(req,native,req,[2,1,0],'barrier')
        with self.assertRaises(ValueError):check_role(req,native,req[::-1],[2,0,0],'ready')

    def test_ready_must_beat_both_controls_in_every_cell(self):
        cells={f'{r}-{w}-{m}':{'ms':[t,t],'early':int(m=='ready')}
               for r in (16,48) for w in 'ab' for m,t in [('stock',10),('barrier',10),('ready',8)]}
        self.assertTrue(qualifies(cells))
        cells['16-b-barrier']['ms'][1]=8
        self.assertFalse(qualifies(cells))
