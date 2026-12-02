import unittest
from harpq.v4_completion_replay import check_role, qualifies


class CompletionReplayTest(unittest.TestCase):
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
