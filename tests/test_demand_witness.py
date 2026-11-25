import unittest
from harpq.demand_witness import sample_reads


class DemandWitnessTests(unittest.TestCase):
    def test_weight_reads_are_not_inferred_from_an_empty_trace(self):
        root='/fixture/weights'
        def line(name,n,offset=0):
            return f'pread64(6<{root}/{name}>, "..."..., {n}, {offset}) = {n}'
        meta=[line('manifest.json',32),line('index.bin',80),line('demand.sha256',172)]
        self.assertEqual(sample_reads(meta,root),[])
        self.assertEqual(sample_reads(meta+[line('base.pack',8192,4096)],root),[('base.pack',4096,8192)])
        for lines in ([],meta[:2],meta+['io_uring_enter(4,1,0,0,NULL,8) = 1'],
                      meta+[f'mmap(NULL,4096,PROT_READ,MAP_PRIVATE,7<{root}/refine-3.pack>,0) = 1234']):
            with self.assertRaises(ValueError):sample_reads(lines,root)
