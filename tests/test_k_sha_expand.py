from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))


class NativeAuthTests(unittest.TestCase):
    def test_external_comparison_cannot_promote_a_failed_or_unverified_budget(self):
        from launch_k_wire import auth_budgets,KEEP_PARENT,SEAL
        proof=dict(native_parent=KEEP_PARENT,fixture=SEAL,expand_kernel="abc",cases={str(i):{} for i in range(16)},
                   summary={g:{"contrasts":{"serial:parallel":{"passed":g=="2"}}} for g in ("2","4")})
        self.assertEqual(auth_budgets(proof,"abc"),{2})
        self.assertEqual(auth_budgets(proof,"other"),set())
        self.assertEqual(auth_budgets(proof|dict(native_parent="other"),"abc"),set())

    def test_warm_bytes_must_be_previously_witnessed_not_new_sha_admissions(self):
        from audit_k_cold import verify_auth
        idx={k:{"size":[4096,8192]} for k in ("ram","disk")};slots={"ram":"host"}
        cold=[["ram",2,12288,9600],["disk",2,12288,9600]];warm=[["ram",2,0,0],["disk",2,12288,9600]]
        receipt=dict(frames=4,bytes=24576,admitted=2,checked=2,checked_bytes=12288,digest_bytes=64,mode="parallel")
        verify_auth(receipt,"parallel",idx,slots,cold,warm,1)
        for k,v in (("frames",6),("mode","serial"),("checked_bytes",0),("digest_bytes",32)):
            with self.assertRaises(ValueError):verify_auth(receipt|{k:v},"parallel",idx,slots,cold,warm,1)

    def test_live_counter_requires_authenticated_bytes_and_repeat_witness(self):
        from harpq.k_anchor import layout,put
        from harpq.k_cold import counted_reader
        n="blk.0.attn_q.weight";k="Q4_K";parts=[bytes([12+i])*layout(n,k,128,256,i)[0] for i in range(2)]
        for mode in ("serial","parallel"):
            with TemporaryDirectory() as tmp:
                p=Path(tmp);meta=put(p,n,k,128,256,parts)
                with counted_reader(mode)(p,{n:meta},direct=False) as reader:
                    reader.select([n])
                    for i in range(2):
                        self.assertEqual(reader.load(n,2),(parts,sum(meta["size"])))
                        bill=reader.auth_receipt()
                        self.assertEqual([bill[k] for k in ("mode","frames","bytes","checked","checked_bytes")],
                                         [mode,2,sum(meta["size"]),2*i,i*sum(meta["size"])])
                    f=p/(n+".0");bad=bytearray(f.read_bytes());bad[-1]^=1;f.write_bytes(bad)
                    with self.assertRaises(ValueError):reader.load(n,2)
                    self.assertEqual(reader.auth_receipt(),bill)
                with counted_reader(mode)(p,{n:meta},direct=False) as fresh:
                    with self.assertRaises(ValueError):fresh.load(n,2)
                    self.assertEqual(fresh.auth_receipt()["frames"],0)
        with self.assertRaises(ValueError):counted_reader("pipe")

    def test_same_sixteen_clients_reverse_verification_order_at_each_budget(self):
        from launch_k_host import expand_design
        seq=list(expand_design(auth=True));self.assertEqual(len(seq),16)
        for g in (2,4):
            for row,h in ((1,"own"),(3,"common")):
                modes=[[tag.rsplit("-",1)[1] for tag,r,m,_,b,_ in seq if
                        (g,row,h)==(b,r,m) and tag.startswith(f"c{rep}-")] for rep in (0,1)]
                self.assertEqual(set(modes[0]),{"serial","parallel"});self.assertEqual(modes[0],modes[1][::-1])
