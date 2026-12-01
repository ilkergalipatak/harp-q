import unittest

from harpq.marian_encoder_host import HostRecords
from harpq.marian_encoder_device import DeviceBlock, mixed_trace


class OneGpuBlock(unittest.TestCase):
    def test_two_sources_reuse_only_one_authenticated_block(self):
        tier=HostRecords('bypass',[bytearray(4) for _ in range(3)])
        kept=DeviceBlock(); staging=bytearray(4); scratch=bytearray(3)
        checks=[]; copies=[]; arenas=[]
        def read(i,buf):
            buf[:]=bytes([i])*4
            return 4
        def check(i,buf):
            self.assertEqual(buf[3],i);checks.append(i)
        def allocate():
            arenas.append(bytearray(3));return arenas[-1]
        def upload(dst,data):
            dst[:]=data[:3];copies.append(data[0]);return len(dst)
        for j in range(2):
            events=[];blocks=[]
            for i in range(6):
                dst,size,tag,n=kept.resolve(i,scratch,lambda: tier.acquire(i,staging,read,check),allocate,upload)
                self.assertIs(dst,arenas[0] if i==1 else scratch)
                self.assertEqual(list(dst),[i]*3);events.append([i,size,tag]);blocks.append([i,size,n])
            self.assertEqual((events,blocks),mixed_trace(j,3,4))
        self.assertEqual(len(arenas),1);self.assertEqual(copies,checks)
        self.assertEqual(copies,list(range(6))+[0,2,3,4,5])

    def test_unsuccessful_authentication_or_copy_never_installs_a_resident(self):
        def fail(*_):raise ValueError('injected failure')
        k=DeviceBlock()
        for fetch,upload in [(fail,lambda *_:1),(lambda:(b'a',1,-1),fail)]:
            with self.assertRaises(ValueError):k.resolve(1,None,fetch,lambda:bytearray(1),upload)
            self.assertIsNone(k.slot)

    def test_auditor_rejects_pointer_change_hidden_copy_or_score_drift(self):
        from copy import deepcopy
        from harpq.marian_encoder_device import summarize_rows
        parent=[dict(id=i,sha='same',file_h2d=[5,8]) for i in range(2)]
        rows=[]
        for j in range(2):
            ev,blocks=mixed_trace(j,3,4)
            rows.append(dict(**parent[j],flow=dict(host=ev,encode=blocks,decode=[],arena_after=0,
                    device_after_decode=[4096,3],guest_encode=sum(x[1] for x in blocks),guest_decode=5)))
        r=summarize_rows(rows,parent,3,4)
        self.assertEqual((r['reads'],r['uploads'],r['file'],r['h2d'],r['gpu_hits']),(8,11,32,33,1))
        for key,val in [('device_after_decode',[8192,3]),('device_after_decode',[4096,4]),('decode',[[1,4,3]]),
                        ('guest_encode',1),('encode',rows[0]['flow']['encode'])]:
            bad=deepcopy(rows);bad[1]['flow'][key]=val
            with self.assertRaises(ValueError):summarize_rows(bad,parent,3,4)
        bad=deepcopy(rows);bad[0]['sha']='wrong'
        with self.assertRaises(ValueError):summarize_rows(bad,parent,3,4)
