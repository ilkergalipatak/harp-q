import os
from pathlib import Path
import tempfile
import unittest

from harpq import mixtral_wsl as wsl


GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
OTHER = "GPU-16807bf0-3640-72df-4221-57d4c3d1ae48"
IDLE = f"{GPU}, NVIDIA GeForce RTX 4090, 386, 0"


class WslTests(unittest.TestCase):
    def test_windows_system_pid_and_other_cards_do_not_block(self):
        state = wsl.check_snapshot(GPU, IDLE, f"{OTHER}, 1234\r\n{GPU}, 4\r\n")
        self.assertEqual(state["uuid"], GPU)
        self.assertEqual(state["used_mib"], 386)
        self.assertEqual(wsl.check_snapshot(GPU, IDLE, "")["util_pct"], 0)

    def test_busy_unknown_or_ambiguous_never_passes(self):
        for inventory, processes in [(IDLE, f"{GPU}, 1234"), (IDLE, "[N/A]"),
                (IDLE, f"{GPU}, [N/A]"), (IDLE.replace("386", "1024"), ""),
                (IDLE.replace("386", "[N/A]"), ""), (IDLE.replace(", 0", ", 7"), ""),
                (IDLE.replace(GPU, OTHER), ""), (IDLE.replace("4090", "3090"), ""),
                (IDLE+"\n"+IDLE, ""), ("", "")]:
            with self.subTest(inventory=inventory, processes=processes), self.assertRaises(ValueError):
                wsl.check_snapshot(GPU, inventory, processes)
        for selector in ("0", GPU[:12], GPU+","+OTHER, ""):
            with self.assertRaises(ValueError):
                wsl.full_gpu(selector)

    def test_lock_rejects_same_card_but_releases_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            with wsl.gpu_lock(GPU, Path(tmp)):
                with self.assertRaises(BlockingIOError), wsl.gpu_lock(GPU, Path(tmp)):
                    pass
                with wsl.gpu_lock(OTHER, Path(tmp)):
                    pass
            with wsl.gpu_lock(GPU, Path(tmp)):
                pass
