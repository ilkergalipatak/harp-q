import unittest
from harpq.demand_witness import sample_reads, full_scan_reads, opening_pair


class DemandWitnessTests(unittest.TestCase):
    def test_contrast_counts_time_to_each_real_token_without_extrapolating(self):
        def row(ttft,decode):
            return dict(launch_to_token_ns=ttft,decode_ns=decode,tokens=[1,2,3,4])
        modes={'eager':row(100,[3,2,2]),'fast':row(16,[3,2,2]),'demand':row(11,[4,6,5])}
        r=opening_pair(modes)
        self.assertEqual(r['fast_minus_demand_ns'],[5,4,0,-3])
        self.assertEqual(r['portable_minus_fast_ns'],[84]*4)
        self.assertEqual(r['completion_ns']['demand'],26)
        modes['demand']['tokens'][0]=7
        with self.assertRaises(ValueError):opening_pair(modes)
    def test_full_scan_requires_every_canonical_block_once_and_no_sidecar(self):
        root='/fixture/weights'
        def line(name,offset,n):
            return f'pread64(8<{root}/{name}>, ""..., {n}, {offset}) = {n}'
        meta=[line('manifest.json',0,12),line('index.bin',0,40)]
        sizes={'base.pack':65536+4096,'boot.pack':0}
        chunks=[line('base.pack',0,65536),line('base.pack',65536,4096)]
        self.assertEqual(full_scan_reads(meta+chunks,root,sizes),{'reads':2,'bytes':69632})
        for seq in (chunks[:1],chunks[::-1],chunks+chunks[:1],chunks+[line('demand.sha256',0,44)]):
            with self.assertRaises(ValueError):full_scan_reads(meta+seq,root,sizes)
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
