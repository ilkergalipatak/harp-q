import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from harpq.lazy_experts import LazyExperts


class LazyExpertTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);self.live=set();self.peak=0
        self.catalog={'version':1,'experts':[
            {'matrices':[f'{e}.{k}' for k in range(3)],'manifest_sha256':hashlib.sha256(str(e).encode()).hexdigest()}
            for e in range(8)]}
        p=self.root/'expert-set.json';b=json.dumps(self.catalog).encode();p.write_bytes(b)
        self.sha=hashlib.sha256(b).hexdigest()

    def add(self,e):
        p=self.root/f'expert-{e}';p.mkdir();(p/'manifest.json').write_bytes(str(e).encode())

    def open(self,path):
        live=self.live;live.add(path);self.peak=max(self.peak,len(live))
        class Session:
            def close(self): live.remove(path)
            def project(self,name,*args): return name
        return Session()

    def test_only_requested_experts_exist_lru_bounds_and_reopens(self):
        for e in (1,2,7):self.add(e)
        with LazyExperts(self.root,self.sha,0,self.open) as pool:
            self.assertFalse(self.live)
            for e in (1,2,1,7,2):self.assertEqual(pool.project(f'{e}.0',None,1,1),f'{e}.0')
            self.assertEqual(pool.opens,[0,1,2,0,0,0,0,1])
            self.assertEqual(self.peak,2)
        self.assertFalse(self.live)
        with self.assertRaises(RuntimeError):pool.project('1.0',None,1,1)

    def test_retained_layer_does_not_open_unrequested_experts(self):
        for e in (1,2,7):self.add(e)
        with LazyExperts(self.root,self.sha,0,self.open,capacity=8) as pool:
            for e in (1,2,1,7,2):pool.project(f'{e}.0',None,1,1)
            self.assertEqual(pool.opens,[0,1,1,0,0,0,0,1])
        with self.assertRaises(ValueError):LazyExperts(self.root,self.sha,0,self.open,capacity=9)

    def test_wrong_catalog_or_missing_or_changed_selected_manifest_fails_before_open(self):
        with self.assertRaises(ValueError):LazyExperts(self.root,'0'*64,0,self.open)
        with LazyExperts(self.root,self.sha,0,self.open) as pool:
            with self.assertRaises(FileNotFoundError):pool.project('2.0',None,1,1)
            self.add(2);(self.root/'expert-2/manifest.json').write_text('3')
            with self.assertRaises(ValueError):pool.project('2.0',None,1,1)
            with self.assertRaises(ValueError):pool.project('8.0',None,1,1)
            self.assertFalse(self.live)

    def test_current_token_pins_only_its_two_sessions_without_eager_open(self):
        for e in (0,2,6):self.add(e)
        with LazyExperts(self.root,self.sha,0,self.open) as pool:
            for e in (2,6):pool.project(f'{e}.0')
            with pool.protect_current((2,0)):
                self.assertEqual(sum(pool.opens),2)
                pool.project('0.0');pool.project('2.0')
                with self.assertRaises(ValueError):pool.project('6.0')
                with self.assertRaises(RuntimeError):
                    with pool.protect_current((6,2)):pass
            self.assertEqual(pool.opens,[1,0,1,0,0,0,1,0])
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                with pool.protect_current((2,0)):raise RuntimeError('interrupted')
            pool.project('6.0')
            self.assertEqual(self.peak,2)
            for bad in ((),(2,2),(0,9),(True,3),(0,1,2)):
                with self.assertRaises(ValueError):
                    with pool.protect_current(bad):pass
        self.assertFalse(self.live)

    def test_manifest_change_during_native_open_closes_unpublished_session(self):
        self.add(2)
        def race(path):
            session=self.open(path)
            (path/'manifest.json').write_bytes(b'changed')
            return session
        with LazyExperts(self.root,self.sha,0,race) as pool:
            with self.assertRaisesRegex(ValueError,'SHA-256'):pool.project('2.1',None,1,1)
            self.assertFalse(self.live);self.assertEqual(pool.opens,[0]*8)
