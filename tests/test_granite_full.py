import hashlib
import unittest
import numpy as np
from harpq.granite_full import exact_rows, qualify_pair


class FullGraniteTests(unittest.TestCase):
    def test_duplicate_scope_or_missing_full_row_cannot_qualify_pair(self):
        a=dict(pass_full=True,group="scope-1",exe="build",scores="scores",routes="routes",io="traffic")
        b={**a,"group":"scope-2"}
        qualify_pair(a,b)
        for changed in ({"group":"scope-1"},{"pass_full":False},{"exe":"other"},{"io":"different"},
                        {"scores":"different"},{"routes":"different"}):
            with self.assertRaises(ValueError):qualify_pair(a,{**b,**changed})

    def test_vocab_not_just_argmax_and_no_partial_history(self):
        words=np.array([[3,1],[2,0]],dtype="<f4")
        pins=[hashlib.sha256(row).hexdigest() for row in words]
        self.assertEqual(exact_rows(words,pins,2),[True,True])
        words[1,1]=1
        self.assertEqual(exact_rows(words,pins,2),[True,False])
        with self.assertRaises(ValueError):exact_rows(words[:1],pins,2)
        words[0,1]=np.nan
        with self.assertRaises(ValueError):exact_rows(words,pins,2)
