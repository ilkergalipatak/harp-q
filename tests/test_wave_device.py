import unittest


class WaveDeviceTest(unittest.TestCase):
    def test_next_parents_before_previous_terminal_but_no_cross_layer_handoff(self):
        from harpq.wave_device import join_device
        from harpq.terminal_chain import BASE,MID,TAIL
        seq=[BASE,MID,BASE,MID,TAIL,'expand',TAIL,'expand',BASE,MID,'expand',BASE,MID,'expand']
        build=lambda seq:[(3*i+1,3*i+2,0 if k=='expand' else k,'expand' if k=='expand' else 'h2d') for i,k in enumerate(seq)]
        v=join_device(build(seq),False,layers=2,groups=2)
        self.assertEqual(v[0,2],(13,14));self.assertEqual(v[8,3],(22,23))
        self.assertNotIn((16,2),v)
        wrong=seq[:2]+[TAIL,'expand']+seq[2:4]+seq[6:]
        for bad in (wrong,seq[:-1],seq+[TAIL]):
            with self.assertRaises(ValueError):join_device(build(bad),False,layers=2,groups=2)
