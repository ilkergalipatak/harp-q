import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from harpq.granite_extent import bundle,span
from harpq.granite_rtn_wire import projection_bill


class GraniteExtentTests(unittest.TestCase):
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
