import unittest
from harpq.torch_projection import _opening


class PacketOpeningTests(unittest.TestCase):
    def test_external_pin_selects_single_read_with_unchanged_all_stage_cache(self):
        h='a'*64
        def opts(**kw):
            return _opening(256<<20,0,**dict(selective_base=False,compact_ram=False,
                   reuse_stage_source=True,extent_reads=False,trusted_demand_sha256=None,second_ram=False)|kw)
        self.assertEqual(opts(),('hq_open_stage_source',(0,)))
        self.assertEqual(opts(trusted_demand_sha256=h),('hq_open_demand_stage_source',(0,h.encode())))
        self.assertEqual(opts(extent_reads=True,selective_base=True,trusted_demand_sha256=h),
                         ('hq_open_demand_extent_source',(1,h.encode())))
        for kw in (dict(trusted_demand_sha256='a'*63),dict(trusted_demand_sha256=h,reuse_stage_source=False),
                   dict(trusted_demand_sha256=h,selective_base=True),dict(extent_reads=True)):
            with self.assertRaises(ValueError):opts(**kw)
