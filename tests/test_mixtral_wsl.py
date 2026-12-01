import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from harpq import mixtral_wsl as wsl


GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
OTHER = "GPU-16807bf0-3640-72df-4221-57d4c3d1ae48"
IDLE = f"{GPU}, NVIDIA GeForce RTX 4090, 386, 0"
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO/"scripts"))


class WslTests(unittest.TestCase):
    def test_windows_telemetry_does_not_inherit_a_long_wsl_working_directory(self):
        with patch.object(wsl.subprocess,"check_output",side_effect=[IDLE,""]*2) as proc, patch.object(wsl.time,"sleep"):
            wsl.verify_admission(GPU,wsl.check_idle(GPU))
        self.assertEqual([c.kwargs.get("cwd") for c in proc.call_args_list],["/"]*4)

    def test_interop_probes_cannot_consume_the_live_token_pipe(self):
        with patch.object(wsl.subprocess,"check_output",side_effect=[IDLE,""]*2) as proc, patch.object(wsl.time,"sleep"):
            wsl.verify_admission(GPU,wsl.check_idle(GPU))
        self.assertEqual([c.kwargs.get("stdin") for c in proc.call_args_list],[subprocess.DEVNULL]*4)

    def test_utilization_tail_needs_two_new_consecutive_zero_samples(self):
        proc=f"{GPU}, 4"
        active=IDLE.replace(", 0", ", 1")
        with patch.object(wsl.subprocess,"check_output",side_effect=[
                IDLE,proc,active,proc,IDLE,proc,IDLE,proc]), patch.object(wsl.time,"sleep"):
            pair=wsl.check_idle(GPU)
        wsl.verify_admission(GPU,pair)
        with patch.object(wsl.subprocess,"check_output",side_effect=[active,proc]*12), \
                patch.object(wsl.time,"sleep"), self.assertRaisesRegex(ValueError,"settle"):
            wsl.check_idle(GPU)
        for inventory,pids in [(active,f"{GPU}, 1234"),(IDLE.replace(", 0",", [N/A]"),proc)]:
            with patch.object(wsl.subprocess,"check_output",side_effect=[inventory,pids]), \
                    patch.object(wsl.time,"sleep"), self.assertRaises(ValueError):
                wsl.check_idle(GPU)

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

    def test_plan_needs_no_files_or_device_and_binds_every_worker(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/"does not exist"
            proc = subprocess.run(["/bin/bash", str(REPO/"scripts/mixtral_horizon_wsl.sh"),
                "--plan", GPU], env=dict(os.environ, HARPQ_WSL_BASE=str(base), PYTHON=sys.executable),
                capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            jobs = json.loads(proc.stdout)
            self.assertEqual([j[2:4] for j in jobs], [["bf16","0"],["dense","22"],["trace","22"],
                             ["dense","33"],["trace","33"],["dense","32"],["trace","32"]])
            self.assertTrue(all(j[j.index("--wsl-gpu")+1] == GPU for j in jobs))
            self.assertTrue(all(str(base/"assets"/"package") in j for j in jobs))
            self.assertEqual(["--shard" in j for j in jobs], [True]+[False]*6)
            self.assertFalse(base.exists())

    def test_busy_mid_run_prevents_next_worker_and_worker_env_is_masked(self):
        from types import SimpleNamespace
        import run_mixtral_phase as run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(root=root, long_decode=True, wsl_gpu=GPU, plan=False,
                                   panel=root, package=root, shard=root/"s", trace=root/"t")
            with patch.object(wsl, "check_idle", side_effect=[[{},{}], ValueError("occupied")]), \
                    patch.dict(os.environ, HOME=tmp), patch.object(run.subprocess,"run") as worker:
                with self.assertRaisesRegex(ValueError, "occupied"):
                    run.main(args)
            self.assertEqual(worker.call_count, 1)
            self.assertEqual(worker.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], GPU)
            self.assertEqual((root/"workers.log").read_text().splitlines(), ["starting bf16","completed bf16"])

    def test_audit_rejects_mixed_host_or_unbound_uuid(self):
        from audit_mixtral_vo import outcomes, LIB, RECEIPT
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"report.json"
            rec = dict(mode="dense", p=22, panel="panel", lib=wsl.TRACE_SHA, receipt=RECEIPT,
                       device="NVIDIA GeForce RTX 4090", torch="2.7.1+cu126", data=[1],
                       wsl_gpu=GPU, profile=wsl.PROFILE)
            path.write_text(json.dumps(rec))
            self.assertEqual(outcomes(path.parent,"dense",22,"panel",1,wsl_gpu=GPU), [1])
            for gpu,changes in [(OTHER,{}), (None,{}), (GPU,dict(lib=LIB)), (GPU,dict(wsl_gpu=None)),
                                 (GPU,dict(profile="unknown")), (GPU,dict(torch="other"))]:
                path.write_text(json.dumps(rec|changes))
                with self.assertRaises(ValueError):
                    outcomes(path.parent,"dense",22,"panel",1,wsl_gpu=gpu)

    def test_transfer_gate_rejects_short_or_missing_source_without_opening_cuda(self):
        from mixtral_wsl_probe import check_assets, FIRST
        with tempfile.TemporaryDirectory() as tmp:
            assets=Path(tmp)
            with self.assertRaises(FileNotFoundError):
                check_assets(assets)
            (assets/FIRST).write_bytes(b"not the first shard")
            with self.assertRaisesRegex(ValueError, "wrong first shard"):
                check_assets(assets)
