import unittest

from harpq.scaling import checkpoint_table, conventional_row


class ScalingTests(unittest.TestCase):
    def test_cumulative_read_cost_and_launch_time_are_not_per_step(self):
        steps = [dict(rows=2, end_ns=n, token=i, counts={'ssd_physical': b, 'weight_h2d': b-1})
                 for i, (n,b) in enumerate([(130,13),(141,10),(153,10),(168,10)])]
        r = checkpoint_table(100,120,steps,width=2,lengths=(2,4,8))
        self.assertEqual([x['ssd_physical'] for x in r],[13,23,43])
        self.assertEqual([x['weight_h2d'] for x in r],[12,21,39])
        self.assertEqual(r[-1]['setup_ns'],20)
        self.assertEqual(r[-1]['prefill_ns'],48)
        self.assertEqual(r[-1]['launch_to_token_ns'],68)
        for bad in (steps[:-1], [dict(steps[0],end_ns=119)]+steps[1:],
                    [dict(steps[0],rows=1)]+steps[1:], [dict(steps[0],counts={})]+steps[1:]):
            with self.assertRaises(ValueError): checkpoint_table(100,120,bad,width=2,lengths=(2,4,8))

    def test_external_placement_and_token_clock_fail_closed(self):
        lines='0 1 100 112 133\n1 2 100 112 140\n2 3 100 112 146\n3 4 100 112 150\n'
        log='load: offloaded 2/33 layers to GPU\nload: CUDA0 model buffer size = 241.22 MiB\nload: CPU_Mapped model buffer size = 3820.17 MiB'
        r=conventional_row([9]*16,2,lines,log)
        self.assertEqual((r['launch_to_token_ns'],r['prefill_ns'],r['decode_ns']),(33,21,[7,6,4]))
        for output,stderr in ((lines.replace('112 146','112 138'),log),(lines[:-15],log),
                              (lines,log.replace('2/33','0/33')),(lines,log.replace('CUDA0','CPU'))):
            with self.assertRaises(ValueError): conventional_row([9]*16,2,output,stderr)
