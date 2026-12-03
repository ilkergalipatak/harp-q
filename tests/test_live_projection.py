import unittest


class ProjectionContract(unittest.TestCase):
    def test_resident_inputs_and_exact_model_ledger(self):
        from harpq.live_projection import check_step
        base=dict(j=0,tokens=16,read=[1,33030144],h2d=[1,33030144],hits=[0,0],
                  input='a'*64,output='b'*64,next_same=True,d2h=[917504,262144])
        check_step(base,0)
        decode=dict(base,j=1,tokens=1,read=[0,0],hits=[1,33030144],d2h=[57344,16384])
        check_step(decode,1)
        for bad in (dict(decode,read=[1,33030144]),dict(decode,next_same=False),
                    dict(decode,d2h=[917504,262144]),dict(decode,output='?')):
            with self.assertRaises(ValueError):check_step(bad,1)
