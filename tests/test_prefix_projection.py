import unittest


class PrefixProjectionContract(unittest.TestCase):
    def test_prefix_reads_exactly_its_ordered_packets_without_activation_copies(self):
        from harpq.prefix_projection import verify_io
        for p in (1,2,3,4):
            r=dict(effective=p,stop=0,requests=p*64,chunks=p*64,discarded=0,gpu_hits=0,ram_hits=0,
                   ssd_physical=p*15728640,activation_h2d=0,activation_d2h=0)
            verify_io(r,p)
            for k in ('ssd_physical','effective','activation_h2d','chunks'):
                with self.assertRaises(ValueError):verify_io(dict(r,**{k:r[k]+1}),p)
