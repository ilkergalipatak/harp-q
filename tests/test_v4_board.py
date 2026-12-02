import unittest
from harpq.v4_board import board_peak


class BoardTest(unittest.TestCase):
    def test_requires_idle_start_contiguous_observations_and_real_device(self):
        rows=[[f'2026/12/02 10:00:0{i//4}.{250*(i%4):03d}','device',str(v)]
              for i,v in enumerate([0,0,1930,1930,1930,0])]
        self.assertEqual(board_peak(rows,'device')['peak_mib'],1930)
        for bad in (rows[2:], rows[:2]+rows[2:3], rows[:2]+[rows[-1]]*4,
                    rows[:2]+[['2026/12/02 10:00:10.000','device','1930']]+rows[3:]):
            with self.assertRaises(ValueError):board_peak(bad,'device')
        with self.assertRaises(ValueError):board_peak(rows,'other')
