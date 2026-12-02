import unittest


class ReclaimTrialTest(unittest.TestCase):
    def test_requires_identical_limits_before_and_after_and_keeps_one_byte_overshoot(self):
        from harpq.reclaim_trial import scope_result
        limits=[1472<<20,1536<<20,0]
        def snap(peak,high=0,kill=0):
            return dict(scope="run-a.scope",limits=limits,peak=peak,
                        events=dict(oom=0,oom_kill=kill,high=high,max=0))
        self.assertEqual(scope_result(snap(100),snap(1536<<20,12))["over"],0)
        self.assertEqual(scope_result(snap(100),snap((1536<<20)+1,1))["over"],1)
        for bad in (dict(snap(200),limits=[1536<<20,1536<<20,0]),
                    dict(snap(200),scope="run-b.scope"),snap(90),snap(200,kill=1)):
            with self.assertRaises(ValueError):scope_result(snap(100),bad)

    def test_native_io_measures_same_8_positions_from_an_unbroken_history(self):
        from harpq.reclaim_trial import native_steps
        pos=[0,*range(16,64)]
        log="\n".join(f"history_step {p} {16 if p==0 else 1} 1000000\nhistory_io {p} {4096*i} {4096*(i+1)}"
                      for i,p in enumerate(pos))
        self.assertEqual(native_steps(log),([1.]*9,[4096]*9))
        for bad in (log+":bad",log.replace("history_io 18","history_io 17"),
                    log.replace("8192 12288","8192 8191")):
            with self.assertRaises(ValueError):native_steps(bad)
