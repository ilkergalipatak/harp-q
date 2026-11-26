import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.quantization import quantize_progressive
from harpq.moe_demand import GROUPS, group_options, seal_groups


def put(path, obj):
    b=json.dumps(obj).encode()
    path.write_bytes(b)
    return hashlib.sha256(b).hexdigest()


class MoeDemandTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.d=Path(tmp.name); self.r='a'*64

    def test_loading_policy_never_opens_an_expert_path(self):
        # No group directories, receipt, or pack files exist in this test.
        pins={g:hashlib.sha256(g.encode()).hexdigest() for g in GROUPS}
        doc=dict(version=1,receipt=self.r,groups=pins)
        f=self.d/'demand-set.json'; h=put(f,doc)
        opts=group_options(self.d,self.r,'demand',h)
        for g in GROUPS:
            self.assertEqual(opts(self.d/g),dict(reuse_stage_source=True,extent_reads=True,trusted_demand_sha256=pins[g]))
            packet=group_options(self.d,self.r,'demand-stage',h)
            self.assertEqual(packet(self.d/g),dict(reuse_stage_source=True,trusted_demand_sha256=pins[g]))
        with self.assertRaises(ValueError):opts(self.d/'unexpected')
        for mode in ('stage','extent'):
            with self.assertRaises(ValueError): group_options(self.d,self.r,mode,h)
        for pin in (None,'0'*64):
            with self.assertRaises(ValueError):group_options(self.d,self.r,'demand',pin)
            with self.assertRaises(ValueError):group_options(self.d,self.r,'demand-stage',pin)
        for change in (dict(receipt='b'*64),dict(version=True),dict(groups={**pins,'../x':self.r}),
                       dict(groups={}),dict(groups={**pins,'attention':'bad'})):
            with self.assertRaises(ValueError):group_options(self.d,self.r,'demand',put(f,{**doc,**change}))
        f.unlink()
        self.assertEqual(group_options(self.d,self.r,'stage',None)(self.d/'attention'),dict(reuse_stage_source=True))
        self.assertEqual(group_options(self.d,self.r,'extent',None)(self.d/'attention'),dict(reuse_stage_source=True,extent_reads=True))

    def test_offline_seal_binds_every_manifest_and_swapped_table_is_rejected(self):
        q=quantize_progressive(np.ones((128,128),dtype='f4'))
        (self.d/'experts').mkdir()
        pins=[]
        for i,g in enumerate(GROUPS):
            write_chunked_container(self.d/g,{f'w{i}':q})
            pins.append(hashlib.sha256((self.d/g/'manifest.json').read_bytes()).hexdigest())
        c=put(self.d/'experts/expert-set.json',dict(version=1,experts=[dict(manifest_sha256=x) for x in pins[1:]]))
        r=put(self.d/'receipt.json',dict(attention=pins[0],catalog=c))
        with self.assertRaises(ValueError):seal_groups(self.d,'0'*64)
        h=seal_groups(self.d,r); opts=group_options(self.d,r,'demand',h)
        sub=self.d/GROUPS[-1]; key=opts(sub)['trusted_demand_sha256']
        with ChunkedContainerReader(sub,trusted_demand_sha256=key) as reader:
            self.assertTrue(reader.read_chunk('w8',0,0))
        with self.assertRaises(FileExistsError):seal_groups(self.d,r)
        (sub/'demand.sha256').write_bytes((self.d/'attention/demand.sha256').read_bytes())
        with self.assertRaises(ValueError):ChunkedContainerReader(sub,trusted_demand_sha256=key)

    def test_one_expert_negative_view_cannot_mutate_the_source_or_copy_idle_experts(self):
        from harpq.moe_demand import probe_view
        src=self.d/'src'; group=src/'experts/expert-2';group.mkdir(parents=True)
        (src/'experts/expert-5').mkdir()
        for f in (src/'demand-set.json',src/'experts/expert-set.json',group/'base.pack',group/'refine-1.pack'):
            f.write_bytes(b'original')
        target=self.d/'v';probe_view(src,target,2,{'refine-1.pack'})
        new=target/'experts/expert-2/base.pack';new.write_bytes(b'damaged')
        self.assertEqual((group/'base.pack').read_bytes(),b'original')
        self.assertFalse((new.parent/'refine-1.pack').exists())
        self.assertFalse((target/'experts/expert-5').exists())
        with self.assertRaises(FileExistsError):probe_view(src,target,2,set())
