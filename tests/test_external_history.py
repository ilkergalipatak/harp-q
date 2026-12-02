import unittest

from harpq.external_history import clock, link_screen, external_log, prefix_screen, guest_reads
from harpq.anchor_packets import frame_size
from harpq.anchor_residency import sizes


class ExternalHistory(unittest.TestCase):
    def test_os_counter_may_stay_flat_but_cannot_move_backwards(self):
        lines=['history_io 0 0 80']+[f'history_io {i} 80 80' for i in range(16,64)]
        self.assertEqual(guest_reads('\n'.join(lines)),(80,[0]*48))
        for bad in [lines[:-1],lines[:2]+['history_io 17 79 80']+lines[3:],
                    lines[:-1]+['history_io 63 82 81']]:
            with self.assertRaises(ValueError): guest_reads('\n'.join(bad))

    def test_counterfactual_caps_never_charge_gpu_residents_or_invent_deeper_prefixes(self):
        meta={'shape':[128,128],'size':[frame_size(128,j) for j in range(4)]}
        step={'row':8192,'sources':['gpu','disk','ram'],
              'base':[['a',4,0,0],['b',3,*sizes(meta,3)],['c',1,0,sizes(meta,1)[1]]]}
        got=prefix_screen(step,dict.fromkeys('abc',meta))
        for d in range(1,5):
            self.assertEqual(got[d-1],8192+sizes(meta,min(d,3))[1]+sizes(meta,1)[1])
        step['base'][1][3] -= 1
        with self.assertRaises(ValueError): prefix_screen(step,dict.fromkeys('abc',meta))

    def test_control_cannot_pass_without_its_memory_or_cuda_witness(self):
        log = ('scope /sys/fs/cgroup/a/run-sample.scope 2147483648 0\n'
               'ggml_cuda_init: found 1 CUDA devices:\n  Device 0: NVIDIA GeForce RTX 4090\n'
               'load_tensors: offloaded 14/33 layers to GPU\n'
               'CUDA0 model buffer size = 1762.19 MiB\nCPU_Mapped model buffer size = 2403.18 MiB\n'
               'history_step 0 16 100\n'+''.join(f'history_step {p} 1 10\n' for p in range(16,64))+
               'peak 2147483648\noom 0\noom_kill 0\n')
        self.assertEqual(external_log(log,2,14)['clock']['count'],46)
        for bad in [log.replace('14/33','10/33'),log.replace('oom_kill 0','oom_kill 1'),
                    log.replace('peak 2147483648','peak 2147483649'),log+log,
                    log.replace('scope 2147483648 0','scope 2147483648 1')]:
            with self.assertRaises(ValueError): external_log(bad,2,14)

    def test_excludes_prefill_and_only_first_two_width_one_clocks(self):
        steps = [(0, 16, 9000000000), (16, 1, 8000000000), (17, 1, 7000000000)]
        steps += [(i, 1, 1000000 * (i - 17)) for i in range(18, 64)]
        got = clock(steps)
        self.assertEqual(got['mean_ms'], 23.5)
        self.assertAlmostEqual(got['p95_ms'], 43.75)
        for bad in (steps[:-1], steps[:2]+steps[3:], list(reversed(steps)),
                    [*steps[:-1], (63, 1, 0)], [(0, 1, 8), *steps[1:]]):
            with self.assertRaises(ValueError): clock(bad)

    def test_ceiling_is_one_direction_and_does_not_predict_a_speedup(self):
        # Gen4 x16: even ignoring line coding and packets, <=32e9 B/sec.
        got = link_screen(4000000000, 3600000000, 50)
        self.assertEqual(got['raw_link_floor_ms'], 125)
        self.assertEqual(got['parent_only_floor_ms'], 112.5)
        self.assertEqual(got['minimum_bytes_to_avoid'], 2400000000)
        self.assertEqual(link_screen(4000000000, 3600000000, 200)['minimum_bytes_to_avoid'], 0)
        for bad in [(1, 2, 1), (0, 0, 1), (4, 3, float('nan'))]:
            with self.assertRaises(ValueError): link_screen(*bad)
