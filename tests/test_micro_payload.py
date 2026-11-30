from pathlib import Path
import sys
import tempfile
import unittest
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
try:from micro_native_payload import verify_files
finally:sys.path.pop(0)


class MicroPayloadTests(unittest.TestCase):
    def test_exact_bytes_only_and_mismatched_file_is_not_silently_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"page";f.write_bytes(b"abcd")
            files={"grouped/page":(4,sha256(b"abcd").hexdigest(),f)}
            self.assertEqual(verify_files(files),4)
            f.write_bytes(b"abce")
            with self.assertRaises(ValueError):verify_files(files)

    def test_refuses_a_symlink_even_when_its_target_has_the_right_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            f=Path(directory)/"page";f.write_bytes(b"a")
            link=f.with_name("link");link.symlink_to(f)
            with self.assertRaises(ValueError):verify_files({"page":(1,sha256(b"a").hexdigest(),link)})
