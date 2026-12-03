import socket
import unittest

import numpy as np


class LiveKVTest(unittest.TestCase):
    def test_exact_is_bitwise_and_tolerance_is_separate(self):
        from harpq.live_kv import compare
        ref=np.array([0.,2.],dtype='<f4').tobytes()
        self.assertEqual(compare(ref,ref),(True,True,0.))
        changed=np.array([-0.,2.],dtype='<f4').tobytes()
        self.assertEqual(compare(ref,changed),(False,True,0.))
        self.assertFalse(compare(ref,np.array([0.,3.],dtype='<f4').tobytes())[1])
        with self.assertRaises(ValueError):compare(ref,np.array([0.,np.nan],dtype='<f4').tobytes())

    def test_wire_fails_closed_on_short_frame(self):
        from harpq.live_kv import receive
        a,b=socket.socketpair()
        with a,b:
            a.sendall(b'12345');a.shutdown(socket.SHUT_WR)
            self.assertEqual(receive(b,3),b'123')
            with self.assertRaises(EOFError):receive(b,3)
