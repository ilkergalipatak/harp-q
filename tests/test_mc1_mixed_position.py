import unittest


class MixedPosition(unittest.TestCase):
    def test_second_write_is_still_required_but_catch_up_is_not(self):
        from harpq.mc1_mixed_position import MixedPosition
        m=MixedPosition(list(range(16)))
        self.assertIsNone(m.prompts[1]);m.accept(0,39);m.accept(0,40)
        with self.assertRaises(ValueError):m.next('paired')
        m.admit(list(range(20,36)))
        states=[]
        while batch:=m.next('paired'):
            states.append([(i,len(v),len(m.tokens[i])) for i,v in batch])
            for i,_ in batch:m.accept(i,41+i)
        self.assertEqual(states,[[(0,1,2),(1,16,0)],[(0,1,3),(1,1,1)],[(1,1,2)],[(1,1,3)]])
