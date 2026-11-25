import unittest
from harpq.demand_cli import opening_options


class DemandCliTests(unittest.TestCase):
    def test_optional_opening_cannot_admit_an_unverified_checkpoint(self):
        self.assertEqual(opening_options('original','original',None,False),{})
        with self.assertRaises(ValueError):opening_options('unrelated','original','a'*64,True)
        with self.assertRaises(ValueError):opening_options('original','original','a'*64,False)
        for bad in ('', 'Q'*64, 'A'*64):
            with self.assertRaises(ValueError):opening_options('original','original',bad,True)
        self.assertEqual(opening_options('original','original','a'*64,True),{'trusted_demand_sha256':'a'*64})

    def test_repaired_mistral_requires_its_named_pin_and_explicit_mode(self):
        from harpq.repaired_envelope import PACKAGE,DEMAND_TABLE
        for pin in (None,'a'*64):
            with self.assertRaises(ValueError):opening_options(PACKAGE,'original',pin,True,repaired=True)
        with self.assertRaises(ValueError):opening_options(PACKAGE,'original',DEMAND_TABLE,True)
        self.assertEqual(opening_options(PACKAGE,'original',DEMAND_TABLE,True,repaired=True),
                         {'trusted_demand_sha256':DEMAND_TABLE})
