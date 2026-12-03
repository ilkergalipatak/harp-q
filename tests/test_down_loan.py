from concurrent.futures import ThreadPoolExecutor
from threading import Event
import unittest


class DownLoanTest(unittest.TestCase):
    def test_event_completion_not_torch_return_controls_reuse(self):
        from harpq.down_loan import fence_upload
        class Event:
            def __init__(self):self.steps=[];self.ready=False
            def record(self):self.steps.append('record')
            def synchronize(self):self.steps.append('wait')
            def query(self):return self.ready
        e=Event()
        with self.assertRaises(RuntimeError):fence_upload(e)
        self.assertEqual(e.steps,['record','wait'])
        e.ready=True;fence_upload(e)

    def test_alias_held_until_upload_returns_and_not_reissued(self):
        from harpq.down_loan import DownLoan
        key=(1,23,'down',4096,4,'seal',55);storage=bytearray(b'abcd')
        for early in (False,True):
            started=Event()
            def fetch(k):started.set();return memoryview(storage)
            with ThreadPoolExecutor(1) as pool:
                q=DownLoan(pool.submit,fetch,storage,early);q.open(key)
                if early:self.assertTrue(started.wait(3))
                else:self.assertFalse(started.is_set())
                with self.assertRaises(ValueError):q.idle()
                view=q.borrow(key);self.assertIs(view.obj,storage)
                with self.assertRaises(ValueError):q.idle()
                q.release(key);q.idle()
                with self.assertRaises(ValueError):q.open(key)

    def test_bad_generation_size_backing_and_checksum_never_publish(self):
        from harpq.down_loan import DownLoan
        k=(1,23,'down',4096,4,'seal',55);storage=bytearray(4)
        for bad in ('stale','short','other','badproof','double'):
            def fetch(key):
                if bad=='badproof':raise ValueError('bad digest')
                return memoryview(bytearray(4) if bad=='other' else storage)[:3 if bad=='short' else 4]
            with ThreadPoolExecutor(1) as pool:
                q=DownLoan(pool.submit,fetch,storage,True);q.open(k)
                if bad=='double':q.borrow(k)
                with self.assertRaises(ValueError):
                    q.borrow((2,*k[1:]) if bad=='stale' else k)
                q.abort()
                with self.assertRaises(ValueError):q.idle()

    def test_abort_observes_background_failure_before_reuse(self):
        from harpq.down_loan import DownLoan
        def fail(k):raise OSError('short')
        with ThreadPoolExecutor(1) as pool:
            q=DownLoan(pool.submit,fail,bytearray(4),True)
            q.open((1,23,'down',4096,4,'seal',55))
            with self.assertRaisesRegex(OSError,'short'):q.abort()


class RoutedLoanTest(unittest.TestCase):
    def test_external_target_does_not_arm_a_native_scratch_loan(self):
        from harpq.down_loan import native_layers
        candidates={i:4096 for i in range(23,32)}
        self.assertEqual(native_layers(candidates,()),tuple(range(23,32)))
        self.assertEqual(native_layers(candidates,(4,14,16,26)),(23,24,25,27,28,29,30,31))
        with self.assertRaises(ValueError):native_layers(candidates,(26,26))
