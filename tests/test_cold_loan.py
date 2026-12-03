from concurrent.futures import ThreadPoolExecutor
import unittest


class ColdLoanTest(unittest.TestCase):
    def test_only_the_next_cold_layer_of_this_request_can_issue_a_read(self):
        from harpq.down_loan import ColdDownLoan
        def key(epoch,l):return epoch,l,f'model.layers.{l}.mlp.down_proj',4096,4096,'a'*64,32*epoch+l
        storage=bytearray(4096)
        for early in (False,True):
            calls=[]
            def fetch(k):calls.append(k);return memoryview(storage)
            with ThreadPoolExecutor(1) as p:
                q=ColdDownLoan(p.submit,fetch,storage,early,9);k=key(9,0)
                for bad in (key(0,0),key(10,0),key(9,1),(*k[:2],'other',*k[3:]),
                            (*k[:3],3,*k[4:]),(*k[:5],'bad',k[-1])):
                    with self.assertRaises(ValueError):q.open(bad)
                self.assertFalse(calls)
                for l in range(32):
                    k=key(9,l);q.open(k)
                    with self.assertRaises(ValueError):q.open(key(9,l+1))
                    self.assertIs(q.borrow(k).obj,storage);q.release(k)
                with self.assertRaises(ValueError):q.open(key(9,32))
                self.assertEqual(calls,[key(9,l) for l in range(32)])
