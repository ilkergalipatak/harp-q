import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_marian_policy_clock import qualify_clock


class PolicyClockAuditTests(unittest.TestCase):
    def test_admission_and_every_static_matrix_must_match_before_scoring(self):
        ref=dict(static_control="folded",fixed=[0]*6,admission=[{"matrix_sha":"h"}]*6,
                 arm="stream",teacher=False,streamed=True,view="v",panel="p",core="c",cal="a",
                 gpu="g",torch="t",cache="folded",retained_gpu_host_bytes=[0,0])
        m=dict(ref,policy_period=2,clock_period=None,setup_window=[5,15],clock_window=[16,100],
               host_cap=4<<30,swap=0,peak=1024,torch_peak=512,events="oom 0\noom_kill 0",group="run-b")
        self.assertEqual(qualify_clock(m,ref,2),("run-b",5,100))
        for bad in (dict(admission=[]),dict(static_control="cached"),dict(peak=0),
                    dict(clock_period=2),dict(policy_period=1),dict(setup_window=[5,17])):
            with self.assertRaises(ValueError):qualify_clock(dict(m,**bad),ref,2)
