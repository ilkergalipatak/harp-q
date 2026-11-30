import unittest
from harpq.micro_teacher import Teacher64,parse_inputs,row_loss,oracle_inputs


class TeacherTests(unittest.TestCase):
    def test_block_history_is_teacher_only_and_suffix_control_never_sees_the_label(self):
        from harpq.micro_teacher import block_history,block_jobs
        row=list(range(65))
        self.assertEqual(block_history(row,False),row[:64])
        altered=block_history(row,True)
        self.assertEqual(altered,row[:16]+row[16:64][::-1])
        wire=Teacher64(altered,block=True);wire.ready()
        self.assertEqual(len(wire.inputs),64)
        for i,token in enumerate(altered):wire.accept(i,token,31999)
        self.assertEqual((wire.pos,wire.inputs),(64,altered))
        self.assertEqual(len(set(block_jobs())),6)
        with self.assertRaises(ValueError):block_history(row[:64],True)
        with self.assertRaises(ValueError):Teacher64(altered,block=1)

    def test_oracle_prefix_removes_only_the_future_positions(self):
        text=' '.join(map(str,range(64)))
        self.assertEqual(oracle_inputs(text,True),list(range(16)))
        self.assertEqual(oracle_inputs(text,False),list(range(64)))
        with self.assertRaises(ValueError):oracle_inputs(text+' 64',True)
    def test_archived_loss_is_next_token_not_self_prediction(self):
        import numpy as np
        ids=[1,0]*32+[1];x=np.zeros((64,32000),dtype=np.float32)
        x[np.arange(64),ids[1:]]=10
        self.assertAlmostEqual(row_loss(x,ids),np.log1p(31999*np.exp(-10)),places=10)
        with self.assertRaises(ValueError):row_loss(x,ids[:-1])
    def test_only_fixed_next_inputs_are_released_after_the_prompt(self):
        ids=list(range(64));wire=Teacher64(ids);wire.ready()
        self.assertEqual(wire.inputs,ids[:16])
        for pos,t in enumerate(wire.inputs):
            self.assertEqual(t,ids[pos]);wire.accept(pos,t,2)
        self.assertEqual((wire.pos,wire.inputs),(64,ids))  # never self-feed or stop on EOS
        with self.assertRaises(ValueError):wire.accept(64,0,1)

    def test_exactly_64_inputs_no_label_or_invalid_id(self):
        good=' '.join(map(str,range(64)))
        self.assertEqual(parse_inputs(good),list(range(64)))
        for bad in (good+' 0','0 '*63,'0 '*63+'32000','0 '*63+'-1'):
            with self.assertRaises(ValueError):parse_inputs(bad)

    def test_reject_reordered_or_unstarted_history(self):
        w=Teacher64([0]*64)
        with self.assertRaises(ValueError):w.accept(0,0,0)
        w.ready()
        for args in ((1,0,1),(0,7,0),(0,0,32000)):
            with self.assertRaises(ValueError):w.accept(*args)
