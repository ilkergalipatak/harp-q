from threading import Event
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from harpq.k_anchor import put,split
from harpq.k_witness import WitnessReader
from harpq.k_window import DenseWindow


class WindowTests(TestCase):
    def test_two_compulsory_bundles_may_start_but_never_a_third_until_consumption(self):
        first,second,third=Event(),Event(),Event()
        events={"a":first,"b":second,"c":third}
        def load(n,k):
            events[n].set()
            return [n.encode()]*k,4096*k
        with DenseWindow(load) as q:
            q.token([("a",2),("b",1),("c",2)])
            self.assertTrue(second.wait(2));self.assertFalse(third.is_set())
            q.begin([]);q.end()
            q.begin([("a",2)])
            with self.assertRaises(ValueError):q.take("b",1)
            self.assertEqual(q.take("a",2),([b"a"]*2,8192))
            self.assertTrue(third.wait(2));q.end()
            with self.assertRaises(ValueError):q.finish()
            q.begin([("b",1),("c",2)]);q.take("b",1);q.take("c",2);q.end();q.finish()
            q.reset();q.token([]);q.begin([]);q.end();q.finish()

    def test_bad_prefix_or_worker_error_never_yields_later_planes(self):
        def load(n,k):raise ValueError("bad dependency")
        with DenseWindow(load) as q:
            with self.assertRaises(ValueError):q.token([("a",1),("a",2)])
            q.token([("a",2),("b",1)])
            with self.assertRaises(ValueError):q.begin([("a",1)])
            q.begin([("a",2)])
            with self.assertRaisesRegex(ValueError,"dependency"):q.take("a",2)
            with self.assertRaises(ValueError):q.reset()

    def test_real_verified_frame_missing_optional_tail_and_changed_base(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);n="blk.0.ffn_up.weight"
            parts=split("Q6_K",np.random.default_rng(11).integers(0,256,(128,210),dtype="u1"))
            m=put(root,n,"Q6_K",128,256,parts)
            with WitnessReader(root,{n:m},direct=False) as reader, DenseWindow(reader.load) as q:
                reader.select([n])
                self.assertEqual(reader.load(n,3)[0],parts)
                (root/(n+".2")).unlink()
                q.token([(n,3)]);q.begin([(n,3)])
                self.assertEqual(q.take(n,3),(parts[:2],sum(m["size"][:2])))
                q.end();q.finish()
                frame=root/(n+".0");changed=bytearray(frame.read_bytes());changed[-1]^=1
                frame.write_bytes(changed);q.token([(n,2)]);q.begin([(n,2)])
                with self.assertRaisesRegex(ValueError,"changed"):q.take(n,2)
