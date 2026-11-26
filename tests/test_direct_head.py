import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace

from harpq.direct_head import DirectHead,check_head_profile
from harpq.repaired_envelope import DEMAND_TABLE
from harpq.forward_read_limit import ForwardReadLimit


class BufferedTestHead(DirectHead):
    # Only this fixture replaces the Linux-only direct I/O calls.
    _open=staticmethod(lambda path:path.open('rb',buffering=0))
    @staticmethod
    def _read(fd,buf,offset):
        data=os.pread(fd,len(buf),offset);buf[:len(data)]=data
        return len(data)


class DirectHeadTests(unittest.TestCase):
    def test_no_streaming_without_joint_single_request_profile(self):
        profile=dict(model='mistral-repaired',embedding_row_index='rows',extent_reads=True,
                     trusted_demand_sha256=DEMAND_TABLE,aligned_read_budget_bytes=1<<32,eligible_prefixes=[2,3])
        check_head_profile(SimpleNamespace(**profile),False)
        for changes in [dict(model='tiny'),dict(embedding_row_index=None),dict(history_verify=True),
                        dict(extent_reads=False),dict(trusted_demand_sha256='a'*64),dict(aligned_read_budget_bytes=None),
                        dict(eligible_prefixes=[])]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                check_head_profile(SimpleNamespace(**(profile|changes)),False)
        with self.assertRaises(ValueError):check_head_profile(SimpleNamespace(**profile),True)

    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup)
        self.path=Path(d.name)/'head'
        self.blocks=[bytes([v])*4096 for v in [7,19]]
        self.report=dict(exact_format='BF16',shape=[2,2048],slab_rows=1,compact_payload_bytes=8192,
                         source_sha256='a'*64,slab_sha256=[hashlib.sha256(b).hexdigest() for b in self.blocks])
        hdr=json.dumps({'lm_head.weight':dict(dtype='BF16',shape=[2,2048],data_offsets=[0,8192])},
                       separators=(',',':')).encode()
        self.header=struct.pack('<Q',4088)+hdr.ljust(4088,b' ')
        self.path.write_bytes(self.header+b''.join(self.blocks))

    def test_all_or_nothing_one_shot_and_verified_order(self):
        with BufferedTestHead(self.path,self.report) as store:
            with self.assertRaises(RuntimeError):store.consume(lambda *_:None)
            ticket=store.request();seen=[]
            with ticket:store.consume(lambda row,buf:seen.append((row,bytes(buf))))
            self.assertEqual(seen,list(enumerate(self.blocks)))
            self.assertEqual((ticket.quote,ticket.charged,ticket.returned,ticket.verified),(8192,8192,8192,2))
            with self.assertRaises(RuntimeError),ticket:pass
            with self.assertRaises(RuntimeError),store.request():pass
            with self.assertRaises(LookupError),store.request():
                store.consume(lambda *_:(_ for _ in ()).throw(LookupError()))
            with store.request():store.consume(lambda *_:None)

    def test_corrupt_or_truncated_second_slab_never_reaches_consumer(self):
        for tail,exc in [(b'z'*4096,ValueError),(b'',OSError)]:
            self.path.write_bytes(self.header+b''.join(self.blocks))
            with BufferedTestHead(self.path,self.report) as store:
                self.path.write_bytes(self.header+self.blocks[0]+tail)
                ticket=store.request();seen=[]
                with self.assertRaises(exc),ticket:store.consume(lambda i,_:seen.append(i))
                self.assertEqual(seen,[0]);self.assertFalse(ticket.finished)

    def test_wrong_header_or_trailing_payload_rejected_before_forward(self):
        for raw in [self.header.replace(b'BF16',b'F16 '),self.header]:
            self.path.write_bytes(raw+b''.join(self.blocks)+(b'x' if raw==self.header else b''))
            with self.assertRaises(ValueError):BufferedTestHead(self.path,self.report)

    def test_joint_admission_one_byte_boundary(self):
        class Session:
            def aligned_read_quotes(self):return [8192]
            def begin_read_limit(self,n):self.guard=n
            def end_read_limit(self):return self.guard
        class Rows(nullcontext):
            quote=charged=returned=4096
            def __enter__(self):self.entered=True
        state=SimpleNamespace(prefix=2,counts=dict(ssd_physical=8192));s=Session();row=Rows()
        with BufferedTestHead(self.path,self.report) as store:
            h=store.request()
            def run(p):p.run(s,state,'decode',(0,),1,lambda:store.consume(lambda *_:None),row_request=row,head_request=h)
            with self.assertRaises(ValueError):run(ForwardReadLimit(20479,[1]))
            self.assertFalse(h.used or hasattr(s,'guard') or hasattr(row,'entered'))
            p=ForwardReadLimit(20480,[1]);run(p)
            self.assertEqual(p.steps[0]['combined_charged'],20480)
            self.assertEqual(p.steps[0]['head_io'],dict(quoted=8192,charged=8192,returned=8192,verified_slabs=2))
