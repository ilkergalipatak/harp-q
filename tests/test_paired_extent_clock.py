import unittest
from copy import deepcopy
import test_equal_cache_clock as previous_clock
from harpq.equal_cache_clock import assess_paired
from harpq.paired_extent import extent, verify_group
from harpq.integrity import crc32c
from hashlib import sha256
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np


class PairedExtentTest(unittest.TestCase):
    def test_invalid_scores_do_not_leave_partial_clock_receipts(self):
        from harpq.equal_cache_clock import write_receipt
        with TemporaryDirectory() as d:
            f = Path(d)/"row.json"
            with self.assertRaises(ValueError):
                write_receipt(f, {"errors": [0., np.float32(np.nan)]})
            self.assertFalse(f.exists())
            write_receipt(f, {"errors": [np.float32(.125)]})
            self.assertEqual(json.loads(f.read_bytes()), {"errors":[.125]})
            with self.assertRaises(FileExistsError):
                write_receipt(f, {})

    def test_prefix_needs_no_child_and_groups_touch_without_padding(self):
        for row in (0, 8, 3576):
            start, base = extent(row, 1)
            self.assertEqual(extent(row, 2), (start, base+8*139264))
            self.assertEqual(base, 8*327680)
            self.assertEqual(start, row*(327680+139264))
        for args in ((7, 2), (3584, 2), (8, 0)):
            with self.assertRaises(ValueError):
                extent(*args)

    def test_corruption_in_either_stage_or_dependency_is_rejected(self):
        h = lambda x: sha256(x).digest()
        entry = struct.pack("<II32s32s32s", crc32c(b"a"), crc32c(b"b"), h(b"a"), h(b"b"), h(b"a"))
        index = entry*8
        verify_group(index, 0, 0, b"a"*8, 1, crc32c)
        verify_group(index, 0, 1, b"b"*8, 1, crc32c)
        for k, data, ix in ((0,b"c"*8,index), (1,b"a"*8,index), (0,b"a"*8,index[:-1]+b"x")):
            with self.assertRaises(ValueError):
                verify_group(ix, 0, k, data, 1, crc32c)

    def test_parent_only_and_coupled_have_distinct_read_and_release_semantics(self):
        from harpq.paired_extent import GroupCursor
        fetches = []
        cursor = GroupCursor(lambda row,stage,**kw: fetches.append((row, kw.get("together",False))),
                             lambda row,stage: (row, stage))
        self.assertEqual(cursor.base(0), (0,0))
        with self.assertRaises(ValueError):
            cursor.read(1,0)
        self.assertEqual(cursor.read(0,8), (8,0))
        for op in (lambda: cursor.base(0), lambda: cursor.read(1,0), lambda: cursor.read(0,16)):
            with self.assertRaises(ValueError):
                op()
        self.assertEqual(cursor.read(1,8), (8,1))
        self.assertEqual(fetches, [(0,False),(8,True)])
        with self.assertRaises(ValueError):
            cursor.read(1,8)

    def test_call_reduction_cannot_be_inferred_from_the_same_bytes(self):
        old = previous_clock.EqualCacheClockTest.scopes()
        records = []
        for block, arms in enumerate((("paired","resident","four","three"),("three","four","resident","paired"))):
            for arm in arms:
                label = "resident" if arm=="paired" else arm
                r = deepcopy(next(x for x in old if x["arm"]==label and x["block"]==block))
                if arm=="paired":
                    r.update(arm=arm,scope=f"paired{block}")
                    for row in r["rows"]:
                        for s in row["steps"]:
                            s[4] = 448
                            s[1] //= 2
                for row in r["rows"]:
                    row["seals"] = ["a"*64]*9
                records.append(r)
        self.assertTrue(assess_paired(records)["comparisons"]["resident"]["pass"])
        bad = deepcopy(records)
        bad[0]["rows"][1]["seals"][3] = "b"*64
        with self.assertRaises(ValueError):
            assess_paired(bad)
        records[0]["rows"][2]["steps"][5][4] = 896
        with self.assertRaises(ValueError):
            assess_paired(records)
