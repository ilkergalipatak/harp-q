import unittest
from harpq.model_phases import PHASES, decode_phases


class ModelPhasesTests(unittest.TestCase):
    def test_release_peaks_only_allow_the_two_new_session_words(self):
        from harpq.model_phases import auth_peaks_match
        old=dict(host_slot=1048576,bookkeeping=74648,gpu_slot=262144)
        new=dict(old,bookkeeping=74664)
        self.assertTrue(auth_peaks_match(old,new))
        for bad in [old,dict(new,host_slot=1048577),dict(new,gpu_slot=262145),dict(new,extra=0)]:
            self.assertFalse(auth_peaks_match(old,bad))

    def test_worker_savings_use_paired_decode_medians_not_ttft(self):
        from harpq.model_phases import worker_saving
        self.assertAlmostEqual(worker_saving([100,102,300],[93,96,400]),(1-96/102)*100)
        for a,b in [([1],[1]),([1,2,3],[0,2,3]),([1,2,3],[-1,2,3])]:
            with self.assertRaises(ValueError):worker_saving(a,b)

    def test_auth_clock_uses_verified_groups_and_reconciles_each_packet(self):
        from harpq.model_phases import auth_clock_step
        row=dict(decode_phases(self.raw,self.ledger,3),matrix='a',
                 extent=dict(groups=1,direct_readv_ns=2,crc_account_ns=1))
        rows=[row,dict(row,matrix='b')]
        ledger={k:2*v for k,v in self.ledger.items()}
        wall=2*row['native_ns']+17
        x=auth_clock_step(rows,['a','b'],ledger,3,2,wall)
        self.assertEqual((x['groups'],x['parts_ns']['crc_account'],x['parts_ns']['outside_native']),(2,2,17))
        for bad,order in [(dict(ledger,ram_hits=7),['a','b']), (ledger,['b','a'])]:
            with self.assertRaises(ValueError):auth_clock_step(rows,order,bad,3,2,wall)

    def test_extent_clocks_replace_parent_and_conserve_wall_time(self):
        from harpq.model_phases import extent_partition
        phase=decode_phases(self.raw,self.ledger,3)
        row=dict(phase,extent=dict(groups=1,direct_readv_ns=2,crc_account_ns=1))
        wall=2*phase['native_ns']+17
        parts=extent_partition([row,row],2,wall)
        self.assertNotIn('ssd_submit_wait',parts)
        self.assertEqual((parts['direct_readv'],parts['crc_account'],parts['ssd_wait_other'],
                          parts['outside_native']),(4,2,4,17))
        self.assertEqual(sum(parts.values()),wall)

    def test_extent_clocks_cannot_borrow_from_another_matrix(self):
        from harpq.model_phases import extent_partition
        phase=decode_phases(self.raw,self.ledger,3)
        for groups,read,crc,expected,wall in [(1,4,2,1,999),(0,1,0,0,999),(1,2,1,2,999),
                                               (3,1,1,3,999),(1,2,1,1,1),(1,-1,0,1,999)]:
            row=dict(phase,extent=dict(groups=groups,direct_readv_ns=read,crc_account_ns=crc))
            with self.subTest(row=row),self.assertRaises(ValueError):extent_partition([row],expected,wall)

    def setUp(self):
        self.ledger=dict(requests=12,gpu_hits=3,ram_hits=4,chunks=12)
        counts=[3,1,3,30,5,5,9,4,9,12,1]
        self.raw=[sum(counts),*counts,*counts]

    def test_decode_has_exclusive_clocks_and_source_counts(self):
        r=decode_phases(self.raw,self.ledger,3)
        self.assertEqual(r['ns']['host_validation'],9)
        self.assertEqual(r['counts']['transfer_enqueue'],9)
        self.assertEqual(r['native_ns'],sum(r['ns'].values()))

    def test_rejects_incomplete_or_inconsistent_timers(self):
        for raw in (self.raw[:-1],[0]+self.raw[1:],self.raw[:1]+[-1]+self.raw[2:]):
            with self.assertRaises(ValueError):decode_phases(raw,self.ledger,3)
        for field in ('stage_seed','ssd_submit_wait','compute_wait_finite','workspace'):
            raw=self.raw.copy();raw[1+len(PHASES)+PHASES.index(field)]+=1
            with self.assertRaises(ValueError):decode_phases(raw,self.ledger,3)

    def test_device_activities_reconcile_and_do_not_double_count_overlap(self):
        from harpq.model_phases import activity_stats
        events=[(0,10,'h2d',7),(8,15,'gemv',0),(16,17,'d2h',4),
                (18,19,'d2h',4),(20,22,'finite',0),(23,24,'finite',0)]
        ledger=dict(weight_h2d=7,requests=1,gpu_hits=0,status_d2h=8,chunks=1)
        d=activity_stats(events,ledger,1)
        self.assertEqual(d['sum_ns']['h2d'],10)
        self.assertEqual((d['union_ns'],d['range_ns']),(20,24))
        for bad in (events[:-1],events+[(10,11,'h2d',1)],[(3,1,'h2d',7)]+events[1:]):
            with self.assertRaises(ValueError):activity_stats(bad,ledger,1)
