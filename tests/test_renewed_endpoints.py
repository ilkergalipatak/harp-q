import unittest


class RenewedEndpointTest(unittest.TestCase):
    def test_requires_every_registered_pair_once_and_distinct_process_scopes(self):
        from harpq.renewed_endpoints import inventory
        def block(b):
            return dict(block=b,arms={m:dict(rows=[4,48+2*b,49+2*b],scope=f'{b}-{m}',board_mib=2500,host_bytes=1400)
                                      for m in ('base','serial','early')})
        records=[block(b) for b in range(8)]
        self.assertEqual(inventory(records)['distinct_scopes'],24)
        for bad in (records[:-1],records[::-1]):
            with self.assertRaises(ValueError):inventory(bad)
        records[1]['arms']['early']['scope']='0-early'
        with self.assertRaises(ValueError):inventory(records)

    def test_only_an_unscored_windows_gpu_admission_timeout_can_be_resumed(self):
        from harpq.transport_refusal import unscored_timeout
        s=dict(status=1,after=dict(events=dict(high=0,max=0,oom=0,oom_kill=0)))
        log='idle=check_idle(GPU)\nsubprocess.TimeoutExpired: /mnt/c/Windows/System32/nvidia-smi.exe timed out after 10 seconds'
        files={'board.csv','scope.json'}
        self.assertTrue(unscored_timeout(s,log,files))
        for bad in [files|{'scores.f32'}, files|{'worker.json'}]:
            self.assertFalse(unscored_timeout(s,log,bad))
        self.assertFalse(unscored_timeout(s,log.replace('check_idle','history'),files))
