import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from export_w4_trace import report_file


class W4ExportTests(unittest.TestCase):
    def test_existing_report_is_used_and_raw_is_never_mistaken_for_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);report=d/'capture.qdrep';report.write_bytes(b'ready')
            self.assertEqual(report_file(d,self.fail,self.fail),report)
            report.unlink()
            with self.assertRaisesRegex(ValueError,'no complete'):
                report_file(d,self.fail,self.fail)

    def test_orphan_raw_trace_requires_matching_importer_and_successful_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);raw=d/'capture.qdstrm';raw.write_bytes(b'retained raw');out=d/'capture.nsys-rep'
            with self.assertRaisesRegex(ValueError,'version'):
                report_file(d,lambda:('2022.4.2.50','2022.4.2.51'),self.fail)
            versions=lambda:('2022.4.2.50','2022.4.2.50')
            with self.assertRaisesRegex(ValueError,'produce'):
                report_file(d,versions,lambda a,b:None)
            def convert(a,b):
                self.assertNotEqual(a,raw)
                self.assertEqual(a.read_bytes(),raw.read_bytes())
                self.assertEqual(b,out)
                a.write_bytes(b'importer appended telemetry')
                b.write_bytes(b'converted')
            self.assertEqual(report_file(d,versions,convert),out)
            self.assertEqual(raw.read_bytes(),b'retained raw')
