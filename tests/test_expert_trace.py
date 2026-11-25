import sys
from pathlib import Path
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_lazy_experts import trace_gate


class ExpertTraceTests(unittest.TestCase):
    def test_audit_requires_all_successful_opens_after_routing_and_no_attempt_at_absent_expert(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp).resolve();tree=root/'packages';out=root/'run';trace=root/'trace'
            marker=f'openat(AT_FDCWD,"{out}/router-ready",O_CREAT) = 4<{out}/router-ready>'
            lines=[f'openat(3<{tree}/expert-{e}>,"{name}",O_RDONLY) = 4<{tree}/expert-{e}/{name}>'
                   for e in (2,6) for name in ('manifest.json','index.bin','boot.pack','base.pack',
                                                'refine-1.pack','refine-2.pack','refine-3.pack')]
            def check(rows):
                trace.write_text('\n'.join(rows));return trace_gate(trace,tree,out)
            self.assertEqual(set(check([marker,*lines])),{'2','6'})
            for bad in ([marker,*lines[:-1]], [lines[0],marker,*lines],
                        [marker,*lines,f'openat(AT_FDCWD,"{tree}/expert-7",O_RDONLY) = -1 ENOENT']):
                with self.assertRaises(ValueError):check(bad)
