import unittest


class TerminalExchangeTest(unittest.TestCase):
    def test_equal_ram_is_not_equal_storage_traffic(self):
        from harpq.terminal_exchange import exchange_bill
        v=exchange_bill((3*983040,983040),4,[0,4,4,4,0,0,0,4,4])
        self.assertEqual(v,{'paid':4*983040,'added_B':8*4*983040,'saved_B':5*4*983040,
                            'net_B':3*4*983040,'net_calls':16-20})
        for donors,selected,steps in [((1,),4,[0]*9),((983040,),1,[1]*9),
                                      ((983040,),1,[0,2]+[0]*7)]:
            with self.assertRaises(ValueError):exchange_bill(donors,selected,steps)
