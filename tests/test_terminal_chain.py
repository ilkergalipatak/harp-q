import unittest


class TerminalChainTest(unittest.TestCase):
    def test_readback_checks_both_ends_of_same_sized_lease(self):
        from harpq.terminal_chain import check_edges
        data=memoryview(bytes(range(128)))
        check_edges(data,128,bytes(range(32)),bytes(range(96,128)))
        for size,left,right in [(127,bytes(range(32)),bytes(range(96,128))),
                                (128,bytes(32),bytes(range(96,128))),
                                (128,bytes(range(32)),bytes(32))]:
            with self.assertRaises(ValueError):check_edges(data,size,left,right)

    def test_match_by_device_order_including_fill_and_hits(self):
        from harpq.terminal_chain import align
        def ev(x,n,k='h2d'):return (x,x+1,n,k)
        base,mid,tail=2621440,1114112,983040
        gpu=[ev(1,base),ev(2,tail),ev(3,mid),ev(4,0,'expand'),
             ev(6,base),ev(7,mid),ev(8,0,'expand'),
             ev(10,base),ev(11,mid),ev(12,tail),ev(14,0,'expand')]
        got=align(gpu,['fill','hit','stream'])
        self.assertEqual([g[0] for g in got],[(2,3),None,(12,13)])
        self.assertEqual(got[-1][1],(14,15))
        for broken in (gpu[1:],gpu+[ev(20,tail)],gpu[:7]+gpu[8:],
                       gpu[:1]+[ev(2,mid),ev(3,tail)]+gpu[3:]):
            with self.assertRaises(ValueError):align(broken,['fill','hit','stream'])
