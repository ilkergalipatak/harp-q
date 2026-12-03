import unittest
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from harpq.paid_extents import quote, ranges


class PaidExtentTest(unittest.TestCase):
    def test_launcher_passes_program_then_bank_and_quote(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()/"worker"
            folder.mkdir()
            script=folder/"launch_paid_extents.sh"
            shutil.copyfile(Path(__file__).resolve().parents[1]/"scripts"/script.name,script)
            shim = """
            systemd-run() {
                while [[ $1 != -- ]]; do shift; done; shift
                [[ $# == 4 && $1 == fixture-python && $2 == "$TEST_DIR/replay_paid_extents.py" &&
                   $3 == fixture-bank && $4 == "$TEST_DIR/../cost-quote.json" ]] || return 3
                echo fixture-ok
            }
            sha256sum() { :; }
            source "$TEST_DIR/launch_paid_extents.sh" fixture-bank
            """
            run=subprocess.run(["bash","-c",shim,str(script)], env=dict(os.environ,py="fixture-python",
                    TEST_DIR=str(folder),PYTHONPATH=""),cwd=tmp,text=True,capture_output=True)
            self.assertEqual(run.returncode,0,run.stderr)
            self.assertEqual((folder/"replay.json").read_text().strip(),"fixture-ok")
    def test_range_members_cover_exactly_the_original_frames_within_commit_barriers(self):
        trace=[(-1,-1,0,4096),(0,0,0,4096),(0,1,0,4096),(1,0,4096,4096),
               (1,1,4096,4096),(1,2,0,4096)]
        plan=ranges(trace,"split",2,8192)
        self.assertEqual([(s,off,n) for s,off,n,members in plan],
                         [(-1,0,4096),(0,0,8192),(1,0,8192),(2,0,4096)])
        recovered=[]
        for stage,off,size,members in plan:
            ends=off
            for k,s,o,n in members:
                self.assertEqual((s,o),(stage,ends))
                ends+=n
                recovered.append((k,s,o,n))
            self.assertEqual(ends,off+size)
        self.assertCountEqual(trace,recovered)
    def test_same_file_contiguous_only_and_cannot_cross_commit_or_layer(self):
        rows=[(-1,-1,0,4096),(0,0,0,4096),(0,1,0,4096),(1,0,4096,4096),(1,1,4096,4096),
              (0,2,0,4096),(1,2,8192,4096),(2,0,8192,4096),(3,0,12288,4096),
              (2,1,8192,4096)]
        rec=quote(rows,"split",2,8192)
        self.assertEqual(rec["before"],10)
        self.assertEqual(rec["after"],7)
        self.assertEqual(rec["bytes"],40960)
        self.assertEqual(quote(rows,"split",2,4096)["after"],10)

    def test_seekable_and_rejected_partial_overlap_duplicate_unaligned(self):
        rows=[(-1,-1,0,4096),(0,0,0,4096),(1,0,4096,4096),(0,1,0,4096),(1,1,4096,4096)]
        self.assertEqual(quote(rows,"seekable",2,8192)["after"],3)
        for bad in ([*rows,rows[-1]], [*rows[:2],(1,0,0,4096)],
                    [*rows[:2],(1,0,4097,4096)], rows[1:]):
            with self.assertRaises(ValueError):
                quote(bad,"seekable",2,8192)
