import copy
import unittest

from harpq.extent_runs import replay_time, paired_gate


class FioGateTest(unittest.TestCase):
    def test_rejects_short_read_wrong_count_or_wrong_backend(self):
        obs = {'error': 0, 'job options': {'ioengine':'io_uring','direct':'1','iodepth':'1',
               'replay_no_stall':'1','read_iolog':'example'}, 'iodepth_level':{'1':100},
               'read':{'io_bytes':8192,'total_ios':2,'short_ios':0,'drop_ios':0,'runtime':10,'clat_ns':{'N':2}},
               'write':{'io_bytes':0,'total_ios':0},'trim':{'io_bytes':0,'total_ios':0}}
        self.assertEqual(replay_time(obs, 'example', 8192, 2), 10)
        for k,field,value in [('read','total_ios',1),('read','short_ios',1),('write','io_bytes',4),
                              ('job options','direct','0'),('iodepth_level','1',99)]:
            changed = copy.deepcopy(obs)
            changed[k][field] = value
            with self.assertRaises(ValueError):
                replay_time(changed, 'example', 8192, 2)

    def test_order_is_paired_and_single_outlier_is_not_a_win(self):
        self.assertEqual(paired_gate([100,80,80,100,100,80,140,100])['wins'], 3)
        self.assertTrue(paired_gate([100,80,80,100,100,80,140,100])['pass'])
        self.assertFalse(paired_gate([100,10,101,100,100,101,101,100])['pass'])
