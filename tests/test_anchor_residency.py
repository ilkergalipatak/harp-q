import unittest

from harpq.anchor_packets import frame_size
from harpq.anchor_residency import choose_slots, expected_step
from harpq.anchor_decode_check import resident_ledger


def matrix(cols):
    return {'shape':[128,cols],'size':[frame_size(cols,i) for i in range(4)]}


class Residency(unittest.TestCase):
    def test_disjoint_contiguous_slots_stable_at_exact_byte_boundary(self):
        m={n:matrix(128) for n in ('c','b','a')};p=dict.fromkeys(m,2)
        size=128*(34+32)
        slots=choose_slots(m,p,size,2*size-1)
        self.assertEqual(slots,{'a':('gpu',0,size),'b':('ram',0,size)})
        self.assertEqual(slots,choose_slots(dict(reversed(m.items())),p,size,2*size-1))
        self.assertEqual(choose_slots(m,p,size-1,size-1),{})
        both=choose_slots(m,p,0,2*size)
        self.assertEqual(both['b'],('ram',size,size))

    def test_cold_and_warm_bills_distinguish_ram_from_gpu(self):
        m={n:matrix(128) for n in 'abc'};p=dict.fromkeys(m,1)
        slots=choose_slots(m,p,4352,4352)
        self.assertEqual(expected_step(m,p,slots,False),[3*8192,3*4352])
        self.assertEqual(expected_step(m,p,slots,True),[8192,2*4352])

    def test_invalid_geometry_budget_or_prefix_rejected(self):
        m={'a':matrix(128)}
        for p,g in [({},0),({'a':0},1),({'a':2},-1),({'a':True},1)]:
            with self.assertRaises(ValueError):choose_slots(m,p,g,0)
        m['a']['size'][1]-=4096
        with self.assertRaises(ValueError):choose_slots(m,{'a':2},0,0)

    def test_warm_receipts_require_correct_tier_and_real_ram_h2d(self):
        m={n:matrix(128) for n in 'abc'};p=dict.fromkeys(m,1)
        slots={'a':['gpu',0,4352],'b':['ram',0,4352]}
        sources=['gpu','ram','disk']
        rows=[['a',1,0,0],['b',1,0,4352],['c',1,8192,4352]]
        self.assertEqual(resident_ledger(m,p,list(m),rows,sources,slots,True),[8192,8704])
        with self.assertRaises(ValueError):resident_ledger(m,p,list(m),rows,sources,slots,False)
        with self.assertRaises(ValueError):resident_ledger(m,p,list(m),rows,sources[::-1],slots,True)
        rows[1][-1]=0
        with self.assertRaises(ValueError):resident_ledger(m,p,list(m),rows,sources,slots,True)
