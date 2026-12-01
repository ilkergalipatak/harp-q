import unittest

from harpq.marian_encoder_host import HostRecords
from harpq.marian_encoder_device import DeviceBlock, mixed_trace


class OneGpuBlock(unittest.TestCase):
    def test_clock_rejects_alias_switch_or_phantom_device_hit(self):
        from harpq.marian_encoder_device import clock_witness
        from harpq.marian_encoder_host import visit_pattern
        for kept in (False,True):
            for j in (0,1):
                e,blocks=mixed_trace(j,3,4) if kept else (
                    visit_pattern('bypass',j,4),[[i,f,3] for i,f,_ in visit_pattern('bypass',j,4)])
                row={'host':e,'blocks':blocks}
                if kept:row['device_after_decode']=[4096,3]
                addr,last=clock_witness(row,j,kept,None,3,4)
                self.assertEqual((addr,last),(4096 if kept else None,blocks))
                with self.assertRaises(ValueError):
                    clock_witness({**row,'device_after_decode':[8192,3]},j,kept,4096,3,4)
                with self.assertRaises(ValueError):
                    clock_witness({**row,'blocks':[[i,4,0] for i in range(6)]},j,kept,None,3,4)

    def test_clock_balances_cap_policy_and_source_direction(self):
        from harpq.marian_encoder_device import clock_schedule
        arms=[clock_schedule(i,4) for i in range(8)]
        forward=[(320,False),(320,True),(336,True),(336,False)]
        self.assertEqual([(c,g) for c,g,_ in arms],forward+forward[::-1])
        self.assertTrue(all(o==[0,1,0,1,2,3] for _,_,o in arms[:4]))
        self.assertTrue(all(o==[0,1,3,2,1,0] for _,_,o in arms[4:]))
        for p,n in [(8,4),(-1,4),(True,4),(2,1)]:
            with self.assertRaises(ValueError):clock_schedule(p,n)

    def test_lower_cap_uses_host_only_then_device_with_no_extra_capacity(self):
        from harpq.marian_encoder_device import lower_schedule,summarize_rows
        self.assertEqual([lower_schedule(i) for i in range(2)],[(320,False),(320,True)])
        with self.assertRaises(ValueError):lower_schedule(2)
        rows=[];parent=[]
        for j in range(2):
            ref=dict(id=j,sha='ref',file_h2d=[2,3]);parent.append(ref)
            events=[[i,0 if j and i%2==0 else 4,i//2 if i%2==0 else -1] for i in range(6)]
            flow=dict(host=events,encode=[[i,f,3] for i,f,_ in events],decode=[],arena_after=0,
                      guest_encode=sum(x[1] for x in events),guest_decode=2)
            rows.append(dict(**ref,flow=flow))
        out=summarize_rows(rows,parent,3,4,kept=False)
        self.assertEqual((out['reads'],out['uploads'],out['gpu_hits']),(9,12,0))
        rows[-1]['flow']['device_after_decode']=[4096,3]
        with self.assertRaises(ValueError):summarize_rows(rows,parent,3,4,kept=False)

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
