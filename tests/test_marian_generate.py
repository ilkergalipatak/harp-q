import unittest
from harpq.marian_generate import blind_rows, free_decode, cap, validate_row


class MarianGenerateTests(unittest.TestCase):
    def test_free_running_uses_only_previous_prediction_and_stops_at_eos(self):
        seen=[]
        def step(t):
            seen.append(t)
            return {5:8,8:1,1:0}[t]
        self.assertEqual(free_decode(step,5,0,32),([8,1,0],False))
        self.assertEqual(seen,[5,8,1])
        self.assertEqual(free_decode(lambda _:7,5,0,3),([7,7,7],True))
        self.assertEqual(free_decode(lambda _:0,5,0,1),([0],False))

    def test_reference_fields_cannot_reach_free_worker(self):
        rows=[dict(id="a",src=[10,0],tgt=[13,0],target="secret reference",doc="A")]
        self.assertEqual(blind_rows(rows),[{"id":"a","src":[10,0]}])
        self.assertEqual([cap(x) for x in (1,40,512)],[32,96,511])

    def test_physical_receipt_rejects_false_eos_and_false_byte_counts(self):
        ref={"id":"a","src":[10,0],"tgt":[11,0]}
        r={"id":"a","ids":[6,0],"capped":False,"file_h2d":[491520,393216],
           "bands":"02"*12}
        validate_row(ref,r,"stream")
        for patch in ({"file_h2d":[1,2]},{"bands":"08"*12},{"ids":[0,6]},{"capped":True}):
            with self.assertRaises(ValueError):
                validate_row(ref,{**r,**patch},"stream")
        validate_row(ref,{**r,"ids":[0,6],"loss":[3.,1.]},"teacher-stream")
