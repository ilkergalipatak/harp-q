import os
import sys
import unittest
from pathlib import Path

from harpq.k_transfer import plane_spans, overlap_ms


class LayoutTests(unittest.TestCase):
    def test_stream_ablation_counterbalances_two_requests_and_a_separate_trace(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from launch_k_requests import series
        from types import SimpleNamespace
        jobs=list(series(SimpleNamespace(streams=True)))
        self.assertEqual([j[-1] for j in jobs],["pair","same","same","pair","same","pair","pair","same","same-time"])
        self.assertEqual({j[3] for j in jobs},{4})

    def test_short_prefix_never_copies_a_missing_plane(self):
        self.assertEqual(plane_spans((164,128),(82,64,64),420), [(0,164,82),(164,292,64)])
        for bad in [(), (164,64), (165,128), (164,128,128,128)]:
            with self.assertRaises(ValueError):
                plane_spans(bad,(82,64,64),420)
        with self.assertRaises(ValueError):
            plane_spans((164,128,128),(82,64,64),419)

    def test_only_simultaneous_gpu_intervals_count(self):
        self.assertEqual(overlap_ms([(0,2),(4,6)],[(1,3),(3,5)]),2)
        self.assertEqual(overlap_ms([(1,2)],[]),0)
        with self.assertRaises(ValueError):
            overlap_ms([(1,2),(1.5,3)],[(1,4)])

    def test_one_regressing_request_pair_cannot_hide_in_the_average(self):
        from harpq.k_transfer import gains
        old=[[10.]*7 for _ in range(4)]
        self.assertTrue(gains(old,[[8.]*7 for _ in range(4)])["passed"])
        bad=[[5.]*7 for _ in range(3)]+[[11.]*7]
        self.assertFalse(gains(old,bad)["passed"])


@unittest.skipUnless(os.environ.get("HARPQ_K_FUSED_LIB"), "requires the selected physical CUDA GPU")
class DeviceTests(unittest.TestCase):
    def test_same_stream_control_reuses_slots_without_a_second_stream(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        import torch
        from k_transfer_device import TransferPair
        from run_k_aux_memory import GPU,wsl
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU)
            ring=TransferPair(288,shared_stream=True)
            self.assertEqual(ring.stream,torch.cuda.current_stream())
            results=[]
            for j in range(6):
                planes=ring.upload([bytes([j])*160,bytes([j+1])*128],(80,64))
                results.append(planes[0].clone());ring.release()
            ring.close()
            self.assertEqual([p.cpu().numpy().tobytes() for p in results],[bytes([j])*160 for j in range(6)])

    def test_reused_slots_wait_for_previous_consumers_and_preserve_missing_tail(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        import torch
        from k_transfer_device import TransferPair
        from run_k_aux_memory import GPU,wsl
        with wsl.gpu_lock(GPU):
            wsl.verify_cuda_mask(GPU)
            ring=TransferPair(420)
            reads=[]
            for i in range(12):
                widths=(82,64,64)
                parts=[bytes([10*i+j])*(2*w) for j,w in enumerate(widths[:i%3+1])]
                planes=ring.upload(parts,widths)
                with self.assertRaises(RuntimeError):
                    ring.upload(parts,widths)
                reads.append(([p.clone() for p in planes],parts))
                ring.release()
            ring.close()
            for planes,parts in reads:
                self.assertEqual([p.cpu().numpy().tobytes() for p in planes],parts)
