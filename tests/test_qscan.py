import unittest
from harpq.qscan import account,PHASES

class ScanClockTests(unittest.TestCase):
    def test_layout_keeps_membership_and_cache_never_uses_future_requests(self):
        import numpy as np
        from harpq.qscan import layout_screen
        # Hot pages are physically 0 and 3, preserving their original relative order.
        seq=np.array([[3,0],[3,4],[2,4]],dtype="u2")
        x=layout_screen(seq,np.array([3,0],"u2"),6,1)
        self.assertEqual(x["new"][:,0].tolist(),[1,2,1])
        self.assertEqual(x["recent"][:,0].tolist(),[2,1,2])
        self.assertEqual(x["static"][:,0].tolist(),[2,1,2])
        with self.assertRaises(ValueError):layout_screen(seq,np.array([0,0]),6,1)

    def test_queue_receipt_must_charge_every_extent_and_only_selected_bytes(self):
        from harpq.qscan import check_queue
        import numpy as np
        choices=np.tile(np.arange(472,dtype="i2")*2,(32,1))
        rows=[[i,472,8,64,472*4096,472] for i in range(32)]
        self.assertEqual(check_queue(choices,rows),[472*4096*32,472*4096*32,472*32])
        for j,wrong in ((1,470),(2,7),(3,65),(4,14<<20),(5,471)):
            bad=[r.copy() for r in rows];bad[-1][j]=wrong
            with self.assertRaises(ValueError):check_queue(choices,bad)

    def test_single_buffer_read_is_bound_to_slot_and_parent(self):
        from harpq.qscan import OneAhead
        seen=[];buf=bytearray(8)
        def read(fd,target):
            seen.append(fd);target[:]=bytes([fd])*8;return len(target)
        with OneAhead(buf,read) as ahead:
            self.assertFalse(ahead.schedule("b",2,resident=False,parents_ok=True))
            self.assertFalse(ahead.schedule("b",2,resident=True,parents_ok=False))
            self.assertEqual(ahead.consume("a",1)[0],8)
            self.assertEqual(buf,bytes([1])*8)
            self.assertTrue(ahead.schedule("b",2,resident=True,parents_ok=True))
            with self.assertRaises(ValueError):ahead.schedule("c",3,resident=True,parents_ok=True)
            with self.assertRaises(ValueError):ahead.consume("c",3)
            with self.assertRaises(ValueError):ahead.consume("b",3)
            n,cost=ahead.consume("b",2)
            self.assertEqual((n,seen,buf),(8,[1,2],bytes([2])*8))
            self.assertEqual(len(cost),3)
            self.assertGreaterEqual(cost[0],cost[1])

    def test_short_async_read_is_never_consumable(self):
        from harpq.qscan import OneAhead
        with OneAhead(bytearray(8),lambda fd,b:7) as a:
            a.schedule("b",2,resident=True,parents_ok=True)
            with self.assertRaises(OSError):a.consume("b",2)

    def test_clocks_partition_cpu_wall_without_adding_cuda_twice(self):
        rows=[[i,1,2,3,4,5,6,700] for i in range(32)]
        values=account(rows,1000)
        self.assertEqual(values["read"],96)
        self.assertEqual(values["auth"],160)
        self.assertEqual(values["other_wall"],328)
        self.assertEqual(values["dma_event"],22400)
        self.assertEqual(set(values),{*PHASES,"other_wall"})
        for bad,wall in [(rows[:-1],1000),(rows[::-1],1000),(rows,671),
                         ([rows[0][:-1],*rows[1:]],1000),([[0,-1,*rows[0][2:]],*rows[1:]],1000)]:
            with self.assertRaises(ValueError):account(bad,wall)
