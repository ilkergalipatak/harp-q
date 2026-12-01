from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))


class OneSlotReplay(unittest.TestCase):
    def test_only_exact_same_layer_parent_and_set_can_save_a_bundle(self):
        from screen_mc1_selector_slot import misses
        a=(1,'parent-A',(8,9));b=(1,'parent-B',(8,9))
        requests=[a,(1,'parent-A',(9,8)),(1,'parent-A',(8,10)),b,(2,'parent-B',(8,9)),b]
        self.assertEqual(misses(requests),[True,False,True,True,True,True])
        with self.assertRaises(ValueError):misses([(1,'parent-A',(9,9))])
