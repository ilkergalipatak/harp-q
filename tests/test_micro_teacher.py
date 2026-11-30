import unittest
from harpq.micro_teacher import Teacher64,parse_inputs


class TeacherTests(unittest.TestCase):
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
