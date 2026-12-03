import unittest

from harpq import first_charge


class ChargeTest(unittest.TestCase):
    def test_pipeline_mapping_is_absent_not_zero_at_setup(self):
        from types import SimpleNamespace
        from harpq.first_charge import parent_slots
        self.assertIsNone(parent_slots(SimpleNamespace(),'model-setup'))
        with self.assertRaises(ValueError):parent_slots(SimpleNamespace(),'after-extent')
        bufs=tuple(object() for _ in range(4))
        self.assertEqual(parent_slots(SimpleNamespace(slots=(bufs[:2],bufs[2:])),'after-extent'),list(bufs))

    def test_mapping_totals_count_only_rss_and_never_expose_paths(self):
        src = ['1200-1400 r--p 0000 00:01 23 /private/torch/lib/libtorch_cpu.so',
               'Size: 999 kB','Rss: 7 kB','Shared_Clean: 3 kB',
               '1400-1800 rw-s 0000 00:02 22 /dev/zero (deleted)','Rss: 8 kB',
               '1800-1900 rw-p 0000 00:00 0','Rss: 9 kB']
        self.assertEqual(first_charge.group_rss(src),{'torch':7168,'shared-anon':8192,'anon':9216})
        for bad in (src[:-1], ['Rss: 1 kB'], src+['Rss: 3 kB']):
            with self.assertRaises(ValueError):first_charge.group_rss(bad)

    def test_signed_gaps_exclude_overlapping_counters(self):
        a=dict(current=100,anon=55,file=40,kernel=4,shmem=30,mapped=10)
        b=dict(current=130,anon=45,file=77,kernel=3,shmem=31,mapped=70)
        self.assertEqual(first_charge.delta(a,b),
                         dict(current=30,anon=-10,file=37,kernel=-1,unassigned=4))

    def test_one_authenticated_read_precedes_any_host_retention(self):
        from harpq.first_charge_audit import check_read
        before=dict(common=[100,80000000],gate=[20000000,28],gpu=80000000,ram=0)
        after=dict(before,common=[101,113030144])
        check_read(before,after)
        for bad in (dict(after,ram=1),dict(after,common=[102,113030144]),
                    dict(after,gate=[20000001,28]),dict(after,gpu=0)):
            with self.assertRaises(ValueError):check_read(before,bad)
