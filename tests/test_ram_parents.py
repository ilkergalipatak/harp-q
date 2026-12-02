import unittest
from harpq.ram_parents import operand_bill, eligible, ram_only_floor, reconcile, parent_floor, disk_stages


class RAMParents(unittest.TestCase):
    def test_prefix_screen_preserves_unlisted_matrices_and_never_adds_a_stage(self):
        from harpq.ram_parents import screened_depth
        self.assertEqual(screened_depth('model.layers.0.mlp.down_proj',2,'all-W6'),2)
        self.assertEqual(screened_depth('model.layers.0.self_attn.v_proj',4,'ffn-W4'),4)
        self.assertEqual(screened_depth('model.layers.0.mlp.gate_proj',3,'ffn-W4'),2)
        self.assertEqual(screened_depth('model.layers.0.mlp.gate_proj',3,'updown-W2'),3)
        self.assertEqual(screened_depth('model.layers.0.mlp.down_proj',3,'updown-W2'),1)
        with self.assertRaises(ValueError):screened_depth('model.layers.0.mlp.up_proj',2,'bad')
    def test_read_receipt_charges_every_file_and_excludes_exactly_one_warmup(self):
        from harpq.ram_parents import sweep_measurements
        files=[['a',0,3<<20,'x'],['b',0,4096,'y']]
        size=(3<<20)+4096
        sweeps=[dict(ns=i*1_000_000,calls=3,bytes=size,guest=size) for i in (99,1,2,3,4,5)]
        r=dict(files=files,sweeps=sweeps,chunk=2<<20,lanes=8,host_gib=2,scope='run-example.scope',
               peak=10000,swap=0,events={'oom':'0','oom_kill':'0'})
        self.assertEqual(sweep_measurements(r,files,2,8),[1.,2.,3.,4.,5.])
        for bad in [dict(r,files=files[::-1]),dict(r,files=files*2),dict(r,sweeps=sweeps[1:]),
                    dict(r,sweeps=[dict(sweeps[0],calls=2)]+sweeps[1:]),dict(r,swap=1),
                    dict(r,sweeps=sweeps[:-1]+[dict(sweeps[-1],guest=0)])]:
            with self.assertRaises(ValueError):sweep_measurements(bad,files,2,8)
    def test_storage_control_uses_only_all_read_ancestor_files_and_no_resident_files(self):
        idx={'one':{'size':[8192,4096]},'two':{'size':[8192,4096]}}
        st={'start':16,'base':[['one',2,12288,111],['two',1,0,90]],'sources':['disk','ram']}
        self.assertEqual(disk_stages(st,idx),[('one',0,8192),('one',1,4096)])
        for bad in [dict(st,start=0),dict(st,sources=['ram','ram']),
                    dict(st,base=[['one',2,8192,111],st['base'][1]])]:
            with self.assertRaises(ValueError):disk_stages(bad,idx)
    def test_only_witnessed_host_hits_can_replace_original_weight_uploads(self):
        a='model.layers.0.mlp.gate_proj'; b='model.layers.0.mlp.up_proj'
        shapes={a:{'shape':[256,128]}, b:{'shape':[256,128]}}
        stage={'start':16,'base':[[a,3,0,0],[b,2,4096,3072]],'sources':['ram','disk'],
               'host_dot':[[a,25088,512,1024,2,3]]}
        normalized,saved,d2h,h2d=reconcile(stage,shapes,{a:25088})
        self.assertEqual(normalized,[[a,3,0,25088],[b,2,4096,3072]])
        self.assertEqual((saved,d2h,h2d),(25088,512,1024))
        self.assertEqual(stage['base'][0][-1],0)
        for bad in [[],[stage['host_dot'][0]]*2,[[a,25088,1024,512,2,3]]]:
            with self.assertRaises(ValueError):reconcile(dict(stage,host_dot=bad),shapes,{a:25088})
        self.assertEqual(parent_floor(1000,300,100),600)
        self.assertEqual(parent_floor(100,300,100),0)
    def test_only_retained_plain_gate_and_attention_are_repacked(self):
        gate='model.layers.0.mlp.gate_proj'
        self.assertTrue(eligible(gate,'ram',3))
        self.assertTrue(eligible('model.layers.31.self_attn.v_proj','ram',4))
        for name,tier,d in [(gate,'disk',3),(gate,'gpu',3),(gate,'ram',2),
                            ('model.layers.4.mlp.up_proj','ram',2),('model.layers.4.mlp.down_proj','ram',3)]:
            self.assertFalse(eligible(name,tier,d))
    def test_fp32_transfers_are_charged_in_their_actual_directions(self):
        self.assertEqual(operand_bill(14336,4096),[16384,57344])
        with self.assertRaises(ValueError):operand_bill(-128,4096)
    def test_even_a_fractional_free_ram_oracle_cannot_save_more_than_its_pool(self):
        self.assertEqual(ram_only_floor(4000,1200),2800)
        self.assertEqual(ram_only_floor(1000,1200),0)
        with self.assertRaises(ValueError):ram_only_floor(-1,1200)
