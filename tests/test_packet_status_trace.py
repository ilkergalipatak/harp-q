import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from packet_status_trace import coverage, status_copies


class PacketStatusTraceTests(unittest.TestCase):
    def test_clips_host_to_device_span_and_does_not_double_count_overlap(self):
        gpu = [(12, 15), (2, 7), (5, 9), (15, 16)]
        host = [(0, 5), (4, 7), (10, 14), (15, 20)]
        self.assertEqual(coverage(gpu, host), dict(
            span_ns=14, gpu_union_ns=11, api_union_ns=16, api_inside_ns=10,
            api_with_gpu_ns=8, api_without_gpu_ns=2, no_gpu_activity_ns=3))

    def test_rejects_empty_or_invalid_intervals(self):
        for events in ([], [(4, 3)], [(2, 2)], [(-1, 5)]):
            with self.assertRaises(ValueError):
                coverage(events, [(1, 2)])

    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            create table CUPTI_ACTIVITY_KIND_MEMCPY (start,end,copyKind,bytes,correlationId,globalPid);
            create table CUPTI_ACTIVITY_KIND_RUNTIME (start,end,correlationId,globalTid,returnValue,nameId);
            create table StringIds (id,value);
            insert into StringIds values(1,'cudaMemcpyAsync_v3020');
            insert into CUPTI_ACTIVITY_KIND_MEMCPY values(30,32,2,4,7,16777216),(37,40,2,8,8,16777216);
            insert into CUPTI_ACTIVITY_KIND_RUNTIME values(15,34,7,16777219,0,1);
        """)

    def test_separates_host_api_and_device_copy_ignores_token_readback(self):
        self.assertEqual(status_copies(self.db, 1), ([(15, 34)], 2))

    def test_rejects_missing_duplicate_wrong_process_or_failed_api(self):
        for mutation in (
            "delete from CUPTI_ACTIVITY_KIND_RUNTIME",
            "insert into CUPTI_ACTIVITY_KIND_RUNTIME select * from CUPTI_ACTIVITY_KIND_RUNTIME",
            "update CUPTI_ACTIVITY_KIND_RUNTIME set globalTid=33554435",
            "update CUPTI_ACTIVITY_KIND_RUNTIME set returnValue=1",
            "update StringIds set value='cudaStreamSynchronize_v3020'",
        ):
            with self.subTest(mutation=mutation):
                self.db.execute('savepoint t')
                self.db.execute(mutation)
                with self.assertRaises(ValueError):
                    status_copies(self.db, 1)
                self.db.execute('rollback to t')
                self.db.execute('release t')
