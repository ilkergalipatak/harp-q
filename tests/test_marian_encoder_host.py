import unittest
from harpq.marian_encoder_host import screen


class EncoderHost(unittest.TestCase):
    def test_three_slots_need_bypass_on_a_six_block_scan(self):
        trace=[[[i,4096,4000] for i in range(6)] for _ in range(4)]
        x=screen(trace,4096,4000)
        self.assertEqual([x[k]['reads'] for k in ('zero','lru','bypass')],[24,24,15])
        self.assertEqual(x['lower_bound'],15)
        self.assertEqual(x['bypass']['host_bytes'],3*4096)
        self.assertEqual(x['bypass']['h2d'],24*4000)

    def test_rejects_repeated_missing_and_fabricated_block_visits(self):
        row=[[i,4096,4000] for i in range(6)]
        for bad in [row[:-1],list(reversed(row)),row[:-1]+row[:1],row[:-1]+[[5,4096,1024]]]:
            with self.assertRaises(ValueError):screen([row,bad],4096,4000)
