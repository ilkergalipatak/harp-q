import unittest

from harpq.marian_history import compare_rows


class HistoricalControl(unittest.TestCase):
    def test_distinguishes_output_from_execution_history(self):
        old=dict(id='1',ids=[4,0],capped=False,bands='00',sources='00',ranges_sha='h',file_h2d=[40,32])
        inputs=[dict(id='1',src=[8,0])]
        current=[dict(old,src=[8,0],sources='02')]
        counts=compare_rows(inputs,[old],current)
        self.assertEqual(counts,dict(ids=1,capped=1,bands=1,sources=0,ranges_sha=1,file_h2d=1))
        with self.assertRaises(ValueError):compare_rows(inputs,[dict(old,id='2')],current)
        with self.assertRaises(ValueError):compare_rows(inputs,[old],[])
