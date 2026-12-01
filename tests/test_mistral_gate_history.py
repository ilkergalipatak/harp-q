import unittest
from copy import deepcopy
from harpq.mistral_gate_scale import GATES
from harpq.mistral_gate_history import apply_catalog, check_calls, jobs


class GateHistory(unittest.TestCase):
    def setUp(self):
        self.old={n:dict(shape=[14336,4096],size=[9,8,8,8],sha=['old']*4) for n in GATES}
        self.new={n:{**m,'sha':['new']*4} for n,m in self.old.items()}
        self.old['model.layers.0.mlp.down_proj']={'opaque':True}

    def test_replaces_only_gate_catalog(self):
        merged=apply_catalog(self.old,self.new)
        self.assertEqual(merged['model.layers.0.mlp.down_proj'],{'opaque':True})
        n=next(iter(GATES))
        self.assertEqual(merged[n]['sha'],['new']*4)
        self.assertEqual(self.old[n]['sha'],['old']*4)
        for key,val in [('shape',[4096,14336]),('size',[9,9,8,8])]:
            v=deepcopy(self.new);v[n][key]=val
            with self.assertRaises(ValueError):apply_catalog(self.old,v)
        with self.assertRaises(ValueError):apply_catalog(self.old,{**self.new,'extra':{}})

    def test_custody_all_49_forwards(self):
        self.assertEqual(jobs(),[(0,'control'),(0,'fit'),(63,'fit'),(63,'control')])
        frame=[[i,2,'disk',100,80] for i in range(32)]
        calls=frame*49
        self.assertEqual(check_calls(calls),1568)
        for bad in (calls[:-1], calls[::-1], [[0,1,'disk',100,80]]+calls[1:],
                    [[0,2,'gpu',100,80]]+calls[1:]):
            with self.assertRaises(ValueError):check_calls(bad)

    def test_mount_precedence_and_stage_exposure(self):
        from harpq.mistral_gate_history import stage_sources
        gate='model.layers.0.mlp.gate_proj'
        self.assertEqual(stage_sources(gate,'fit'), [('fit',gate+'.0'),('fit',gate+'.1')])
        self.assertEqual(stage_sources(gate,'control'), [('original',gate+'.0'),('original',gate+'.1')])
        for role,l,root,prefix,total in [('down',1,'mc1','MC1-',4),('down',0,'mc1','MC1-',3),
                                       ('up',0,'group','',2)]:
            n=f'model.layers.{l}.mlp.{role}_proj'
            self.assertEqual(stage_sources(n,'fit'),[(root,prefix+n+'.'+str(i)) for i in range(total)])

    def test_reference_history_and_numerical_gate(self):
        import numpy as np
        from harpq.mistral_gate_history import spans,fidelity
        self.assertEqual(spans(),[(0,16)]+[(s,s+1) for s in range(16,64)])
        ids=np.tile(np.arange(65)%7,(1,1))
        x=np.random.default_rng(42).normal(size=(64,7)).astype('f4')
        self.assertTrue(fidelity(x,x,ids[0])['pass'])
        bad=x.copy();bad[-1]+=1
        self.assertFalse(fidelity(x,bad,ids[0])['pass'])  # RMS gate even if NLL invariant
        bad=x.copy();bad[17:,0]+=3
        self.assertFalse(fidelity(x,bad,ids[0])['pass'])
        with self.assertRaises(ValueError):fidelity(x,np.full_like(x,np.nan),ids[0])

    def test_pair_scores_all_targets_once(self):
        import numpy as np
        from harpq.mistral_gate_history import summary
        rows={}
        for j in (0,63):
            rows[str(j)]={k:np.full(64,z).tolist() for k,z in [('fit',1.),('control',2.),('q4',1.5)]}
        rows['0']['fit'][:16]=[5.]*16
        r=summary(rows)
        self.assertEqual(r['paired_suffix_targets'],96)
        self.assertEqual(r['suffix_delta_nll'],-1.)
        self.assertEqual(r['rows']['0']['prefill_delta_nll'],3.)
        with self.assertRaises(ValueError):summary({'0':rows['0']})
