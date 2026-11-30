"""Synthetic protocol checks only. These tests never witness a real GPU cap."""
import copy
from hashlib import sha256
import json
from pathlib import Path
import os
import sys
import tempfile
import unittest

from harpq.micro_native_pair import profile, bind_client, load_profile


class NativePairTests(unittest.TestCase):
    @unittest.skipUnless(sys.platform.startswith('linux'),'Linux executable mapping receipt requires procfs')
    def test_observe_actual_running_executable(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        try:from anchor_live_client import witness_mapping
        finally:sys.path.pop(0)
        witness_mapping(Path('/proc/self/maps').read_text().splitlines(),Path('/proc/self/exe'))

    def test_registration_bytes_and_schema_are_bound_before_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'profile.json';p,_=self.fixture()
            raw=json.dumps(p).encode();path.write_bytes(raw)
            self.assertEqual(load_profile(path,sha256(raw).hexdigest()),p)
            with self.assertRaises(ValueError):load_profile(path,'f'*64)
            for version in (2,True,1.0):
                raw=json.dumps(dict(p,version=version)).encode();path.write_bytes(raw)
                with self.assertRaises(ValueError):load_profile(path,sha256(raw).hexdigest())

    def test_maps_require_executable_pages_of_the_registered_inode_not_just_a_name(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        try:from anchor_live_client import witness_mapping
        finally:sys.path.pop(0)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'libclient.so';path.write_bytes(b'x');s=path.stat()
            dev=f'{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}'
            line=f'1234-2345 r-xp 00000000 {dev} {s.st_ino} {path}'
            witness_mapping([line],path)
            for lines in ([line.replace('r-xp','r--p')],[line+' (deleted)'],
                          [line.replace(f' {s.st_ino} ',f' {s.st_ino+1} ')],[]):
                with self.assertRaises(ValueError):witness_mapping(lines,path)

    def fixture(self):
        gpu='GPU-00000000-0000-0000-0000-000000000001'
        pre=dict(gpu=gpu,server=15,start=20,pipe='/run/user/1000/mps',pipe_inode=30,
                 boot='12345678-0000-0000-0000-000000000001',clients='',limit='2560M')
        p=profile('Linux','6.8.0-generic',pre,100,'a'*64,'b'*64,'c'*64,'d'*64)
        r=dict(mode='cap',kernel=p['kernel'],gpu=gpu,rc=0,pid=32,peer=32,hello=f'CLIENT 32 {gpu}',
               reply='CODES 0 2 0',client_cap_mib=2560,pre=pre,post=dict(pre,clients='32'),
               mapped_witness='a'*64,client_lib='a'*64,executable='b'*64,cold={'seal':'d'*64},
               launch=200)
        return p,r

    def test_replay_requires_registered_server_and_artifacts_for_each_engine(self):
        p,r=self.fixture()
        self.assertEqual(bind_client(p,r,'q4'),2560)
        h=dict(r,client_library_sha256='a'*64,cold={'seal':'c'*64})
        self.assertEqual(bind_client(p,h,'harp'),2560)
        for change in ({'client_library_sha256':'e'*64},{'cold':r['cold']}):
            with self.assertRaises(ValueError):bind_client(p,dict(h,**change),'harp')
        for change in ({'mode':'identity'},{'launch':100},{'client_lib':'e'*64},{'mapped_witness':'e'*64},
                       {'executable':'e'*64},{'reply':'IDENTITY'},{'peer':31},{'kernel':'6.6-microsoft-WSL2'},
                       {'pre':dict(r['pre'],boot='12345678-0000-0000-0000-000000000002')},
                       {'post':dict(r['post'],clients='32 33')},{'post':dict(r['post'],start=21)},
                       {'pre':dict(r['pre'],clients='88')},{'post':dict(r['post'],limit='4096M')}):
            with self.assertRaises(ValueError):bind_client(p,dict(r,**change),'q4')

    def test_registration_itself_refuses_wsl_occupied_server_or_missing_pins(self):
        p,r=self.fixture()
        args=['Linux',p['kernel'],r['pre'],100,'a'*64,'b'*64,'c'*64,'d'*64]
        for ix,v in ((0,'Darwin'),(1,'6.6.0-microsoft'),(2,dict(r['pre'],clients='10')),
                     (2,dict(r['pre'],boot='')),(2,dict(r['pre'],limit='4096M')),(4,'pending')):
            a=copy.deepcopy(args);a[ix]=v
            with self.assertRaises(ValueError):profile(*a)
