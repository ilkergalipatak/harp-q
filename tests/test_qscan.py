import unittest
from harpq.qscan import account,PHASES

class ScanClockTests(unittest.TestCase):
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
