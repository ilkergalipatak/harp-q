import unittest
from harpq.v4_wall import Wall


class WallTests(unittest.TestCase):
    def test_nested_intervals_do_not_double_charge(self):
        w=Wall(iter([2,5,9,16]).__next__)
        inner=w.wrap('io',lambda: 42)
        self.assertEqual(w.wrap('fetch',inner)(),42)
        self.assertEqual(w.finish(21),{'calls':{'io':1,'fetch':1},'ns':{'io':4,'fetch':10,'other':7}})

    def test_failed_span_is_charged_and_wall_cannot_go_negative(self):
        w=Wall(iter([1,8]).__next__)
        with self.assertRaises(KeyError):w.wrap('read',lambda:{}[3])()
        with self.assertRaises(ValueError):w.finish(6)
