import unittest
import numpy as np

from harpq.kv_crossover import contrasts


class CrossoverTest(unittest.TestCase):
    def test_rejects_wrong_incoming_keys_stale_LH_seal_and_silent_cache_subsidy(self):
        from copy import deepcopy
        from harpq.kv_crossover import verified_batch
        h = lambda n: f"{n:064x}"
        def step(j, high, old, oracle):
            heavy=high and not old
            mb,n=(1806,672) if heavy else (1596,448)
            return [j,mb,n,mb<<20,old*(210<<20),high*(210<<20),
                    [1.]*8,h(100+j),h(200+j),.001 if oracle else None]
        prefix={s:[step(j,s=="H",s=="H" and j>0,True) for j in range(3)] for s in "LH"}
        parents={"L":[h(1),h(2)],"H":[h(3),h(4)]}
        cells={};inc={}
        for key,sk,sv,high in (("LL","L","L",False),("LH","L","L",True),
                ("HL","H","H",False),("HH","H","H",True),("KH","H","L",True),("VH","L","H",True)):
            inc[key]=[parents[sk][0],parents[sv][1]]
            cells[key]=[step(3,high,False,key in ("LL","HH"))]
            if key in ("LH","HH"):
                cells[key].extend(step(j,j<=6,j<=7,key=="HH" and j<=6) for j in range(4,9))
        r=dict(row=8,prefix=prefix,parents=parents,cells=cells,incoming=inc)
        ref=dict(row=8,steps=[[s[0],s[6],s[7],s[8],s[1],s[2],s[3]] for s in prefix["L"]+cells["LH"]])
        self.assertEqual(verified_batch(r,ref)["LH"].shape,(8,6))
        for kind in ("source","digest","bytes","oracle","cold"):
            z=deepcopy(r)
            if kind=="source":z["incoming"]["KH"][0]=h(1)
            if kind=="digest":z["cells"]["LH"][5][8]=h(999)
            if kind=="bytes":z["cells"]["HH"][0][3]-=4096
            if kind=="oracle":z["cells"]["HH"][2][9]=.02
            if kind=="cold":z["cells"]["HH"][0][4]=210<<20
            with self.assertRaises(ValueError):verified_batch(z,ref)

    def test_signed_history_current_and_combined_effects_on_identical_targets(self):
        x = np.ones((64,6))
        cells = {"LH": 1.2*x, "HH": x, "LL": 1.4*x[:,0],
                 "HL": 1.1*x[:,0], "KH": 1.05*x[:,0], "VH": 1.18*x[:,0]}
        r = contrasts(cells, .9*x)
        for key,val in (("history_at_high",.2),("current_at_low_history",.2),
                        ("history_current_interaction",.1),("high_history_vs_q4",.1),
                        ("low_history_vs_q4",.3),("K_replacement",.15),
                        ("V_replacement",.02),("four_high_history",.2)):
            self.assertAlmostEqual(r[key]["mean"],val)
            self.assertEqual(r[key]["positive"],64)
        self.assertAlmostEqual(r["history_at_high"]["ci"][0],.2)
        with self.assertRaises(ValueError):
            contrasts(dict(cells, HH=x.T),.9*x)
        with self.assertRaises(ValueError):
            contrasts(dict(cells, LL=np.full(64,np.nan)),.9*x)
