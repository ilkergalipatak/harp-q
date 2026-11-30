from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from harpq.k_anchor import HDR, layout, put
from harpq.integrity import crc32c


class AttestTests(unittest.TestCase):
    def test_screen_signature_follows_actual_demand_and_requires_every_frame_once(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from screen_k_attest import demand_signature
        table={("a",0):(b"",b"1"*32,b""),("a",1):(b"",b"2"*32,b""),("b",0):(b"",b"3"*32,b"")}
        traffic=[("b",1,0,0),("a",2,0,0)]
        self.assertEqual(demand_signature(table,traffic),sha256(b"3"*32+b"1"*32+b"2"*32).hexdigest())
        for bad in (traffic[:1],traffic+traffic[:1]):
            with self.assertRaises(ValueError):demand_signature(table,bad)

    def test_external_trial_cannot_rescue_a_failed_internal_budget(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from launch_k_wire import attest_budgets, AUTH_PRIMARY, SEAL
        from screen_k_attest import SCREEN,TABLE
        gate=lambda passed:dict(contrasts={"parallel:attested":dict(passed=passed)})
        rec=dict(parent=AUTH_PRIMARY,seal=SEAL,screen=SCREEN,table=TABLE,expand_kernel="abc",
                 summary={"2":gate(False),"4":gate(True)})
        self.assertEqual(attest_budgets(rec,"abc"),{4})
        for k in ("parent","seal","screen","table","expand_kernel"):
            self.assertFalse(attest_budgets({**rec,k:"bad"},"abc"))

    def test_gpu_gate_requires_frozen_screen_both_arms_and_cold_table(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from launch_k_host import attest_design
        from audit_k_slab import check_attest_pages
        trials=list(attest_design({2}))
        self.assertEqual(len(trials),8)
        self.assertEqual(set(t[4] for t in trials),{2})
        modes=lambda rep:[t[0].rsplit("-",1)[1] for t in trials if t[1]==1 and t[0][1]==str(rep)]
        self.assertEqual(set(modes(0)),{"parallel","attested"});self.assertEqual(modes(1),modes(0)[::-1])
        from screen_k_attest import TABLE
        raw=dict(pin=TABLE,bytes=156232,page_size=4096,pages=39,after=0)
        check_attest_pages(raw)
        for k,v in (("after",1),("bytes",0),("pin","0"*64),("pages",38)):
            with self.assertRaises(ValueError):check_attest_pages({**raw,k:v})
    def test_only_complete_consistent_savings_qualify_for_a_gpu_run(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
        from screen_k_attest import qualify
        def v(ms):return dict(auth_ns=int(ms*1e6),setup_ns=0)
        self.assertTrue(qualify([v(2500),v(2450)],[v(1510),v(1450)],7800)["pass"])
        self.assertFalse(qualify([v(2500),v(2450)],[v(2300),v(2000)],7800)["pass"])
        self.assertFalse(qualify([v(2500),v(2450)],[v(100),v(2460)],7800)["pass"])

    def test_short_final_chunk_is_required_before_first_admission(self):
        from harpq.k_witness import CHUNK
        self.parts=[bytes([i+4])*layout(self.name,self.kind,256,16384,i)[0] for i in range(3)]
        for i in range(3):(self.root/f"{self.name}.{i}").unlink()
        self.index={self.name:put(self.root,self.name,self.kind,256,16384,self.parts)}
        blob=self.enroll();p=self.root/(self.name+".0");raw=bytearray(p.read_bytes())
        self.assertGreater(len(raw),CHUNK)
        with self.reader(blob) as r:
            raw[CHUNK+3]^=1;p.write_bytes(raw)
            with self.assertRaises(ValueError):r.load(self.name,1)
            self.assertEqual(r.auth_receipt()["frames"],0)
    def setUp(self):
        tmp=TemporaryDirectory();self.addCleanup(tmp.cleanup);self.root=Path(tmp.name)
        self.name="blk.0.attn_v.weight"; self.rev="ab"*32; self.kind="Q6_K"
        self.parts=[bytes([i+17])*layout(self.name,self.kind,128,256,i)[0] for i in range(3)]
        self.index={self.name:put(self.root,self.name,self.kind,128,256,self.parts)}

    def enroll(self):
        from harpq.k_attest import enroll
        return enroll(self.root,self.index,self.rev,direct=False,checksum=crc32c)

    def reader(self,blob,**options):
        from harpq.k_attest import attested_reader
        path=self.root/"proof";path.write_bytes(blob)
        cls=attested_reader(path,options.pop("pin",sha256(blob).hexdigest()),options.pop("rev",self.rev))
        return cls(self.root,options.pop("index",self.index),direct=False,**options)

    def test_deterministic_proof_handles_every_prefix_and_immutable_warm_bodies(self):
        blob=self.enroll();self.assertEqual(blob,self.enroll())
        with self.reader(blob) as r:
            r.select([self.name])
            for depth in (1,2,3):
                parts,bill=r.load(self.name,depth)
                self.assertEqual(parts,self.parts[:depth])
                self.assertEqual(bill,sum(self.index[self.name]["size"][:depth]))
            self.assertEqual(r.auth_receipt()["frames"],3)
            self.assertEqual(r.auth_receipt()["checked"],3)

    def test_independent_pin_manifest_geometry_and_exact_length(self):
        blob=self.enroll()
        for data,opts in [(blob,dict(pin="01"*32)),(blob,dict(rev="cd"*32)),
                          (blob[:-1],{}),(blob+b"x",{}),(blob,dict(index={"blk.1.attn_v.weight":self.index[self.name]}))]:
            with self.assertRaises(ValueError):self.reader(data,**opts)

    def test_corrupt_packet_is_rejected_even_on_warm_read(self):
        blob=self.enroll();p=self.root/(self.name+".2");raw=p.read_bytes()
        for warm in (True,False):
            for at in (HDR.size-1,4096,len(raw)-1):
                p.write_bytes(raw)
                with self.reader(blob) as r:
                    r.select([self.name])
                    if warm:r.load(self.name,3)
                    data=bytearray(raw);data[at]^=1;p.write_bytes(data)
                    with self.assertRaises(ValueError):r.load(self.name,3)
                    if not warm:self.assertNotIn((self.name,2),r.records)

    def test_full_enrollment_rejects_invalid_inner_crc_parent_and_missing_residual(self):
        p=self.root/(self.name+".1");raw=p.read_bytes()
        for at in (HDR.size-1,HDR.size-38):
            bad=bytearray(raw);bad[at]^=1;p.write_bytes(bad)
            self.index[self.name]["sha"][1]=sha256(bad).hexdigest()
            with self.assertRaises(ValueError):self.enroll()
        p.unlink()
        with self.assertRaises(ValueError):self.enroll()

    def test_valid_table_still_checks_actual_crc_and_stops_at_missing_parent(self):
        blob=self.enroll()
        with self.reader(blob,checksum=lambda b:crc32c(b)^1) as r:
            with self.assertRaises(ValueError):r.load(self.name,1)
        with self.reader(blob) as r:
            raw=(self.root/(self.name+".0")).read_bytes()
            with self.assertRaises(ValueError):r.verify(self.name,0,len(self.parts[0]),memoryview(raw),bytes([3])*32)
            (self.root/(self.name+".1")).unlink()
            self.assertEqual(r.load(self.name,3),(self.parts[:1],self.index[self.name]["size"][0]))
