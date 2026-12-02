import hashlib
from pathlib import Path
import tempfile
import unittest
from harpq.sidecar_admission import inventory


class SidecarAdmission(unittest.TestCase):
    def test_install_reads_every_byte_but_request_only_checks_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'down.mbl1';p.write_bytes(b'1234')
            cat={'down':{'sha':hashlib.sha256(b'1234').hexdigest()}}
            self.assertEqual(inventory(p.parent,cat,4,'whole'),(['down'],4))
            p.write_bytes(b'bad!')
            self.assertEqual(inventory(p.parent,cat,4,'selected'),(['down'],0))
            with self.assertRaises(ValueError):inventory(p.parent,cat,4,'whole')
            p.unlink()
            self.assertEqual(inventory(p.parent,cat,4,'selected'),([],0))
            with self.assertRaises(FileNotFoundError):inventory(p.parent,cat,4,'whole')

    def test_invalid_size_or_link_is_not_optional_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'a.mbl1';cat={'a':{'sha':'0'*64}}
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError):inventory(root,cat,4,'selected')
            (root/'b').write_bytes(b'1234');p.unlink();p.symlink_to(root/'b')
            with self.assertRaises(ValueError):inventory(root,cat,4,'selected')
