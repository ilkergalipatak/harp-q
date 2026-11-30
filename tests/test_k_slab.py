from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class SlabTests(unittest.TestCase):
    def test_hash_interval_union_counts_only_the_measured_read_once(self):
        from harpq.k_slab import _intersection
        self.assertEqual(_intersection((10,30),[(16,24),(1,18)]),14)
        self.assertEqual(_intersection((10,30),[(3,7),(25,50)]),5)
        self.assertEqual(_intersection((10,30),[(30,35),(1,10)]),0)

    def test_replay_rejects_changed_client_options_or_output_directory(self):
        from audit_k_slab import check_command
        old=["python","-u","script","parent","weights","cert","panel","lib","/a/out/old/packet",
             "--gib","2","--native-auth","parallel"]
        new=old.copy();new[8]="/b/out/test/packet";new[-1]="overlap"
        check_command(new,old,"test","overlap")
        for at,value in [(8,"/b/test/packet"),(10,"4"),(-1,"paced")]:
            bad=new.copy();bad[at]=value
            with self.assertRaises(ValueError):check_command(bad,old,"test","overlap")

    def test_slab_ledger_is_per_frame_not_rounded_after_summing(self):
        from audit_k_slab import slab_ledger
        from harpq.k_slab import SLAB
        inventory={"p":{"size":[SLAB+4096,SLAB+4096]}}
        traffic=[["p",2,2*SLAB+8192,3]]
        good=dict(size=SLAB,slabs=4,read_ns=17,overlap_ns=2)
        slab_ledger(good,"overlap",inventory,traffic)
        slab_ledger(None,"parallel",inventory,traffic)
        for mode,record in (("overlap",{**good,"slabs":3}),("paced",good),
                ("overlap",{**good,"overlap_ns":18}),("parallel",good),("overlap",None)):
            with self.assertRaises(ValueError):slab_ledger(record,mode,inventory,traffic)

    def test_slab_trials_cover_both_limits_with_reversed_mode_order(self):
        from launch_k_host import slab_design
        seq=list(slab_design());self.assertEqual(len(seq),24)
        for g in (2,4):
            for r,h in ((1,"own"),(3,"common")):
                a,b=([t.rsplit("-",1)[1] for t,row,history,_,lim,_ in seq if (row,history,lim,t[1])==(r,h,g,rep)]
                     for rep in ("0","1"))
                self.assertEqual(set(a),{"parallel","paced","overlap"});self.assertEqual(a,b[::-1])

    def test_signed_manifest_alone_cannot_hide_a_bad_crc_parent_or_padding(self):
        from harpq.k_anchor import HDR,layout,put
        from harpq.k_slab import slab_reader
        name="blk.0.attn_q.weight";kind="Q4_K"
        parts=[bytes([i+1])*layout(name,kind,128,256,i)[0] for i in range(2)]
        for stage,offset in [(0,HDR.size-1),(1,HDR.size-38),(0,HDR.size+7),(0,-1)]:
            with TemporaryDirectory() as d:
                root=Path(d);m=put(root,name,kind,128,256,parts);p=root/f"{name}.{stage}"
                raw=bytearray(p.read_bytes());raw[offset]^=1;p.write_bytes(raw)
                m["sha"][stage]=sha256(raw).hexdigest()
                with slab_reader("overlap")(root,{name:m},direct=False) as reader:
                    reader.select([name])
                    with self.assertRaises(ValueError):reader.load(name,stage+1)
                    self.assertNotIn((name,stage),reader.records)
    def test_hash_domains_remain_exact_with_short_final_slab(self):
        from harpq.k_slab import stream_hashes
        data=bytes(range(256))*80
        for overlap in (False,True):
            dst=bytearray(len(data))
            with ThreadPoolExecutor(2) as pool:
                b,f,n,read,hidden=stream_hashes(BytesIO(data),memoryview(dst),14501,pool,overlap,slab=8192)
            self.assertEqual(dst,data)
            self.assertEqual((b,f,n),(sha256(data[4096:4096+14501]).digest(),sha256(data).digest(),3))
            self.assertLessEqual(hidden,read)
            if not overlap:self.assertEqual(hidden,0)

    def test_failed_read_joins_workers_before_reusing_scratch(self):
        from harpq.k_slab import stream_hashes,timed_update
        from threading import Event
        release,finished=Event(),Event()
        class Read:
            calls=0
            def readinto(self,v):
                self.calls+=1
                if self.calls==2:
                    release.set()
                    return 0
                return len(v)
        def worker(ctx,v):
            if not release.wait(3):raise RuntimeError("read was not issued")
            try:return timed_update(ctx,v)
            finally:finished.set()
        with ThreadPoolExecutor(2) as pool:
            with self.assertRaisesRegex(ValueError,"short"):
                stream_hashes(Read(),memoryview(bytearray(16384)),11000,pool,True,slab=8192,update=worker)
            self.assertTrue(finished.is_set())

    def test_base_fallback_then_verified_retry_and_warm_mutation(self):
        from harpq.k_anchor import put,layout
        from harpq.k_slab import slab_reader
        name="blk.0.ffn_up.weight";kind="Q4_K";rows=128;cols=256
        parts=[bytes([i+1])*layout(name,kind,rows,cols,i)[0] for i in range(2)]
        for mode in ("paced","overlap"):
            with TemporaryDirectory() as d:
                root=Path(d);m=put(root,name,kind,rows,cols,parts);p=root/(name+".1")
                bits=p.read_bytes();p.unlink()
                with slab_reader(mode)(root,{name:m},direct=False) as reader:
                    reader.select([name])
                    self.assertEqual(reader.load(name,2),(parts[:1],m["size"][0]))
                    p.write_bytes(bits[:-1]+bytes([bits[-1]^1]))
                    with self.assertRaises(ValueError):reader.load(name,2)
                    self.assertEqual(reader.auth_receipt()["admitted"],1)
                    p.write_bytes(bits)
                    self.assertEqual(reader.load(name,2),(parts,sum(m["size"])))
                    first=reader.slab_receipt().copy()
                    self.assertEqual(reader.load(name,2),(parts,sum(m["size"])))
                    self.assertEqual(reader.slab_receipt(),first)
                    p.write_bytes(bits[:-1]+bytes([bits[-1]^1]))
                    with self.assertRaises(ValueError):reader.load(name,2)
                    self.assertEqual(reader.auth_receipt()["frames"],2)
