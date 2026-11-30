import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np

from harpq.granite_extent import bundle,span,check_ranges,verify_study_order
from harpq.granite_rtn_wire import projection_bill


class GraniteExtentTests(unittest.TestCase):
    def test_no_cross_budget_overlap_or_worker_reuse(self):
        rows=[(str(i),10*i+1,10*i+10) for i in range(24)]
        self.assertEqual(verify_study_order(rows),24)
        self.assertEqual(verify_study_order(rows[:8],qualify_only=True),8)
        with self.assertRaises(ValueError):verify_study_order(rows[:7],qualify_only=True)
        with self.assertRaises(ValueError):verify_study_order(rows,qualify_only=True)
        for changed in (rows[:-1],rows[:4]+[("4",39,50)]+rows[5:],
                        rows[:-1]+[("0",231,240)],rows[4:8]+rows[:4]+rows[8:]):
            with self.assertRaises(ValueError):verify_study_order(changed)

    def test_physical_calls_and_offsets_not_just_payload_bytes(self):
        a,h=projection_bill("input",3);b,j=projection_bill("output",3);c,k=projection_bill("output",4)
        trace=np.array([[0,5,0,3,3,a,h,0],[0,5,1,4,4,c-b,k,2],[0,9,1,3,3,0,0,1]])
        n=a+c-b
        for layout,observed in (("extents",[2,2,n,b]),("stages",[4,4,n,0])):
            check_ranges(trace,layout,observed)
            for i in range(4):
                wrong=observed.copy();wrong[i]+=1
                with self.assertRaises(ValueError):check_ranges(trace,layout,wrong)

    def test_only_requested_prefix_and_only_missing_suffix(self):
        for part in ("input","output"):
            base,base_gpu=projection_bill(part,3)
            for depth in (1,2,3,4):
                file,h2d=projection_bill(part,depth)
                self.assertEqual(span(part,0,depth),(0,file,h2d,depth))
                self.assertEqual(file%4096,0)
                if depth>=3:
                    self.assertEqual(span(part,1,depth),(base,file-base,h2d-base_gpu,depth-3))
                    self.assertEqual(span(part,2,depth),(base,file-base,h2d,depth-3))

    def test_inconsistent_residency_is_not_a_free_read(self):
        for args in (("input",3,4),("output",1,2),("input",2,0),("other",0,3),("input",0,5)):
            with self.assertRaises(ValueError):span(*args)

    def test_bundling_preserves_exact_stage_images_and_never_replaces_an_extent(self):
        with TemporaryDirectory() as d:
            root=Path(d);name="l00_e00_output";part="output";pins=[];stages=[]
            for s in range(4):
                size=projection_bill(part,s+1)[0]-sum(map(len,stages))
                image=bytes([s+1])*size;stages.append(image)
                (root/f"{name}.{s}").write_bytes(image);pins.append(sha256(image).hexdigest())
            bad=[*pins];bad[3]="0"*64
            dst=root/(name+".hqge1")
            with self.assertRaises(ValueError):bundle(root,dst,0,0,part,bad)
            self.assertFalse(dst.exists())
            digest=bundle(root,dst,0,0,part,pins)
            self.assertEqual(digest,sha256(b"".join(stages)).hexdigest())
            self.assertEqual(dst.read_bytes(),b"".join(stages))
            with self.assertRaises(FileExistsError):bundle(root,dst,0,0,part,pins)
            (root/f"{name}.0").write_bytes(stages[0]+b"x")
            with self.assertRaises(ValueError):bundle(root,root/"other",0,0,part,pins)
            self.assertFalse((root/"other").exists())
