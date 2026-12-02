import unittest
from harpq.resident_short_clock import decode_times


class ResidentClockTest(unittest.TestCase):
    def test_uses_only_the_same_eight_steps_and_requires_actual_gpu_placement(self):
        log="load_tensors: offloaded 33/33 layers to GPU\nhistory_step 0 16 1000\n"
        log+="".join(f"history_step {j} 1 {j*1000000}\n" for j in range(16,64))
        self.assertEqual(decode_times(log),list(range(16,24)))
        for broken in (log.replace("33/33","14/33"),log.replace("history_step 17","history_step 18"),
                       log.replace("24000000","0")):
            with self.assertRaises(ValueError):decode_times(broken)
