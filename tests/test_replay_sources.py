import tempfile
import unittest
from pathlib import Path


class ReplaySourcesTest(unittest.TestCase):
    def test_capsule_is_relocatable_and_will_not_hash_unknown_or_escaped_files(self):
        from harpq.replay_sources import source_map
        with tempfile.TemporaryDirectory() as tmp:
            top=Path(tmp);root=top/"private";root.mkdir()
            p=root/"one_gpu.py";p.write_text("enabled=True\n")
            q=root/"thin_step.py";q.write_text("enabled=False\n")
            a=source_map(root,{"one_gpu":p,"thin_step":q})
            self.assertEqual(a["directories"],["."])
            self.assertNotIn(str(top),str(a))
            self.assertEqual(a,source_map(root,{"thin_step":q,"one_gpu":p}))
            external=top/"one_gpu.py";external.write_text("outside")
            for mapping in ({"one_gpu":external},{"unrelated":p},{"thin_step":p}):
                with self.assertRaises(ValueError):source_map(root,mapping)

    def test_vendored_gguf_requires_both_real_reader_sources(self):
        from harpq.replay_sources import gguf_reader_identity
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"gguf";p.mkdir();init=p/"__init__.py";init.touch()
            with self.assertRaises(FileNotFoundError):gguf_reader_identity(Path(tmp),init)
            (p/"gguf_reader.py").write_text("# fixture")
            v=gguf_reader_identity(Path(tmp),init)
            self.assertEqual(set(v),{"gguf/__init__.py","gguf/gguf_reader.py"})
