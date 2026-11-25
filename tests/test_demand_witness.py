import unittest
from harpq.demand_witness import sample_reads, full_scan_reads, opening_pair, long_pair, weight_traffic, scoped_reads


class DemandWitnessTests(unittest.TestCase):
    def test_opening_bytes_do_not_disappear_from_process_ratio(self):
        steps=[dict(ssd_physical=120,ssd_logical=100),dict(ssd_physical=120,ssd_logical=100)]
        v=scoped_reads(steps,[120,122],[80,205,205,328])
        self.assertEqual((v['logical'],v['aligned'],v['setup'],v['forward_blocks'],v['other_after_ready'],v['process']),
                         (200,240,80,242,6,328))
        self.assertTrue(v['packet_le_1p2']);self.assertFalse(v['process_le_1p2'])
        self.assertEqual(v['process_ratio'],1.64)

    def test_too_few_observed_blocks_or_invalid_logical_reads_are_not_evidence(self):
        for steps,blocks,io in [([(9,10)],[12],[0,12]), ([(12,10)],[11],[0,20]),
                                ([(12,10)],[12],[11,20]), ([(12,10)],[12],[10,9,50]), ([(0,0)],[0],[0,1])]:
            with self.assertRaises(ValueError):
                scoped_reads([dict(ssd_physical=p,ssd_logical=l) for p,l in steps],blocks,io)
    def test_packet_amplification_is_not_whole_process_io_or_h2d(self):
        steps=[dict(ssd_physical=4096,ssd_logical=4000,weight_h2d=3000),dict(ssd_physical=8192,ssd_logical=8000,weight_h2d=5000)]
        self.assertEqual(weight_traffic(steps),dict(aligned_bytes=12288,logical_bytes=12000,h2d_bytes=8000,
                                                   aligned_per_logical=12288/12000))
        with self.assertRaises(ValueError):weight_traffic([])
    def test_long_pair_uses_observed_eos_and_reports_ties_without_extrapolation(self):
        a=dict(launch_to_token_ns=9,decode_ns=[1,1,1],tokens=[3,4,5,2])
        b=dict(launch_to_token_ns=7,decode_ns=[2,2,2],tokens=[3,4,5,2])
        result=long_pair(a,b)
        self.assertEqual(result['fast_minus_demand_ns'],[2,1,0,-1])
        self.assertEqual((result['stop'],result['first_fast_ahead']),('eos',4))
        with self.assertRaises(ValueError):long_pair(dict(a,tokens=[3,4,5,6]),dict(b,tokens=[3,4,5,6]))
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
