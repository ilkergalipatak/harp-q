import unittest


class SpinTests(unittest.TestCase):
    def test_stat_comm_may_have_spaces_parentheses_and_policy_is_not_inherited(self):
        from harpq.k_spin import stat_ticks,child_env
        self.assertEqual(stat_ticks(17,"17 (odd) comm) S 1 2 3 4 5 6 7 8 9 10 112 13"),[17,112,13])
        with self.assertRaises(ValueError):stat_ticks(18,"17 (a) S")
        base={"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"}
        self.assertEqual(child_env("default",base),base)
        self.assertEqual(child_env("zero",base)["GOMP_SPINCOUNT"],"0")
        with self.assertRaises(ValueError):child_env("zero",base|{"OMP_WAIT_POLICY":"ACTIVE"})
        self.assertNotIn("GOMP_SPINCOUNT",base)

    def test_cpu_charge_excludes_first_token_and_startup(self):
        from harpq.k_spin import warm_cpu
        v=dict(policy="zero",env={"GOMP_SPINCOUNT":"0","OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"},
               hz=100,ticks=[[7,0,0],[7,100,200]]+[[7,100+i,200+2*i] for i in range(1,8)])
        self.assertEqual(warm_cpu(v,"zero",7),[30]*7)
        for bad in (v|{"ticks":v["ticks"][:-1]},v|{"env":{}},v|{"hz":0}):
            with self.assertRaises(ValueError):warm_cpu(bad,"zero",7)
