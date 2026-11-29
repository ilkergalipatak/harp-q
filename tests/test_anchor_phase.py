import unittest
from harpq.anchor_phase import summarize,ab_order,grade,optimistic_file_floor


class ProfileLedger(unittest.TestCase):
    def test_even_a_fractional_single_pool_cannot_beat_floor(self):
        # Denser 10-byte payload saves 20 framed bytes, then 1/3 of 31 more.
        self.assertEqual(optimistic_file_floor([(30,31),(10,20)],20),21)
        self.assertEqual(optimistic_file_floor([(30,31),(10,20)],0),51)
        self.assertEqual(optimistic_file_floor([(30,31),(10,20)],99),0)
    def test_each_pair_and_each_budget_must_pass(self):
        pairs=list(ab_order())
        self.assertEqual(len(pairs),8)
        self.assertEqual(pairs[0],(0,2,0,(4,1)))
        self.assertEqual(pairs[4],(1,2,0,(1,4)))
        v={(i,g,r):{1:([100,100,300],100),4:([85,95,200],105)} for i,g,r,_ in pairs}
        self.assertTrue(grade(v)['passed'])
        v[1,4,1][4]=([90,96,100],100)
        self.assertFalse(grade(v)['passed'])
        v[1,4,1][4]=([90,95,100],106)
        self.assertFalse(grade(v)['passed'])
        del v[1,2,0]
        with self.assertRaises(ValueError):grade(v)
    def test_sync_transfer_wall_includes_nested_copy_not_device_kernel_sum(self):
        rows=[['~',"<method 'readinto' of '_io.FileIO' objects>",2,40,40],
              ['~','<built-in method _hashlib.openssl_sha256>',2,30,30],
              ['anchor_device.py','upload',3,1,15],
              ['~',"<method 'copy_' of 'torch._C.TensorBase' objects>",4,16,16]]
        p=summarize(rows,100,[6,2],2)
        self.assertEqual(p,dict(read_ns=40,sha_ns=30,upload_wall_ns=15,other_wall_ns=15,
                                fused_stream_ns=8,step_ns=100,read_calls=2,hash_calls=2,uploads=3))
        with self.assertRaises(ValueError):summarize(rows,70,[6,2],2)
        with self.assertRaises(ValueError):summarize(rows,100,[],2)
