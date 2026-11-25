import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from budget_native import trace_source_metadata
import budget_native
from harpq.integrity import sha256_file


class WorkerReportTests(unittest.TestCase):
    def test_repaired_profile_is_limited_to_the_two_short_matched_openings(self):
        for opening in (set(),{'--opening-eager'},{'--opening-fast'},{'--opening-demand'}):
            for long in (False,True):
                self.assertEqual(budget_native.profile_opening_allowed(opening,long),
                                 not long and opening in ({'--opening-fast'},{'--opening-demand'}))

    def test_capture_can_share_a_single_library_identity_with_source_observations(self):
        with tempfile.TemporaryDirectory() as root:
            lib=Path(root)/'fixture';lib.write_bytes(b'library')
            identity={'library':sha256_file(lib)}
            capture={'capture':'uncapped-first-decode-forward'}
            source={'source_mode':'--extent-sources','source_opens':[2,4]}
            for mode,trace,expected in [(False,False,{}),(False,True,capture|identity),
                                        (True,False,source|identity),(True,True,source|capture|identity)]:
                with self.subTest(mode=mode,trace=trace):
                    self.assertEqual(trace_source_metadata({'--extent-sources'} if mode else set(),
                                                           [2,4],trace,lib),expected)
