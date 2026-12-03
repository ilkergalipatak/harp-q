import unittest


class PressureEvidenceTest(unittest.TestCase):
    def test_identifies_first_pressure_and_distinguishes_guest_delta_from_packet_delta(self):
        from harpq.confirmation_pressure import locate
        names = ['python entry','imported incumbent','warm model built, before first forward',
                 *['verified warm step '+str(i) for i in range(9)],'after warm unwound']
        p = [dict(phase=n,events={'high':int(i>=3)},current=10,peak=11,memory={'anon':i})
             for i,n in enumerate(names)]
        rows = [dict(row=r,step=j,accepted=True,guest_delta=0,differences={},
                     mem={'pgmajfault':1},events={'high':1}) for r,stop in [(4,9),(48,4)] for j in range(stop)]
        rows[-1].update(guest_delta=69632,accepted=False,mem={'pgmajfault':2})
        v=locate(p,rows)
        self.assertEqual((v['first_high_phase'],v['extra_guest_bytes'],v['major_fault_delta']),
                         ('verified warm step 0',69632,1))
        for bad in [rows[:-1], [*rows[:-1],dict(rows[-1],differences={'common':'changed'})]]:
            with self.assertRaises(ValueError): locate(p,bad)
        with self.assertRaises(ValueError): locate(p[1:],rows)
