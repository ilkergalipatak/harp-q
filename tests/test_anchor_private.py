import hashlib,os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from harpq.anchor_private import create_copies,check_copies,check_cold_pages


class PrivateWeights(unittest.TestCase):
    def test_same_size_change_even_if_filesystem_reports_identical_timestamps(self):
        with TemporaryDirectory() as t:
            base=Path(t).resolve();src=base/'source';src.write_bytes(b'abc')
            expected={'a':(3,hashlib.sha256(b'abc').hexdigest())}
            root=base/'study';meta=create_copies(root,expected,{'a':src})
            p=root/'a';p.chmod(0o600);p.write_bytes(b'xyz');p.chmod(0o400)
            with patch('harpq.anchor_private._identity',return_value=meta['a']['id']):
                with self.assertRaisesRegex(ValueError,'content'):
                    check_copies(root,expected,meta)

    def test_nonzero_last_page_or_missing_file_fails_even_if_total_pages_match(self):
        expected={'a':(4097,'a'*64),'b':(4096,'b'*64)}
        meta={n:{'id':[1,i+4,size,7,8],'sha':h} for i,(n,(size,h)) in enumerate(expected.items())}
        data=dict(files=2,page_size=4096,pages=3,bytes=8193,before=2,after={'a':[2,0],'b':[1,0]})
        check_cold_pages(expected,meta,data)
        for change in [dict(after={'a':[2,1],'b':[1,0]}),dict(after={'a':[3,0]}),dict(before=4)]:
            with self.assertRaises(ValueError):check_cold_pages(expected,meta,data|change)
        meta['b']['id'][1]=meta['a']['id'][1]
        with self.assertRaises(ValueError):check_cold_pages(expected,meta,data)

    def test_no_shared_inode_and_changed_or_extra_files_are_not_admitted(self):
        with TemporaryDirectory() as t:
            base=Path(t).resolve();src=base/'source';src.write_bytes(b'abc')
            expected={'packs/q.0':(3,hashlib.sha256(b'abc').hexdigest())}
            root=base/'study';meta=create_copies(root,expected,{'packs/q.0':src})
            self.assertNotEqual(src.stat().st_ino,(root/'packs/q.0').stat().st_ino)
            self.assertEqual(check_copies(root,expected,meta),[root/'packs/q.0'])
            with self.assertRaises(FileExistsError):create_copies(root,expected,{'packs/q.0':src})
            extra=root/'unexpected';extra.touch()
            with self.assertRaises(ValueError):check_copies(root,expected,meta)
            extra.unlink();p=root/'packs/q.0';p.chmod(0o600);p.write_bytes(b'xyz');p.chmod(0o400)
            with self.assertRaises(ValueError):check_copies(root,expected,meta)
            p.unlink();os.link(src,p)
            with self.assertRaises(ValueError):check_copies(root,expected,meta)

    def test_wrong_digest_rejected_before_seal(self):
        with TemporaryDirectory() as t:
            base=Path(t).resolve();src=base/'src';src.write_bytes(b'abc')
            with self.assertRaises(ValueError):create_copies(base/'out',{'a':(3,'0'*64)},{'a':src})
