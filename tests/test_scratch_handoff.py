import mmap
import unittest


class ScratchHandoffTest(unittest.TestCase):
    def test_new_scratch_keeps_capacity_and_leaves_no_stale_startup_bytes(self):
        from harpq.scratch_handoff import renew
        old=mmap.mmap(-1,8192);old[:]=b'a'*8192
        with renew(old,4096,4096) as new:
            self.assertTrue(old.closed)
            self.assertEqual(len(new),8192)
            self.assertEqual(new[:],bytes(8192))
            new[:]=b'b'*8192
            self.assertEqual(new[-1:],b'b')

    def test_in_flight_memoryview_aborts_without_closing_or_changing_original(self):
        from harpq.scratch_handoff import renew
        with mmap.mmap(-1,8192) as old:
            old[:4]=b'live'
            with memoryview(old) as loan:
                with self.assertRaises(BufferError):renew(old,4096,4096)
                self.assertEqual(loan[:4],b'live')
            for n in (0,1,8192,12288):
                with self.assertRaises(ValueError):renew(old,n,4096)
            self.assertFalse(old.closed)
