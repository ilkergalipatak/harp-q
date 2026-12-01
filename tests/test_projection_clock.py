import unittest
from types import SimpleNamespace
from harpq.projection_clock import attach, partition, contrast


class ProjectionClock(unittest.TestCase):
    def test_dominance_must_hold_in_both_orderings_and_on_positive_gap(self):
        def block(x):
            return {'queue':{'parts_ms':{'down.other':100+x,'outside':200-x}},
                    'full':{'parts_ms':{'down.other':100,'outside':100}}}
        self.assertEqual(contrast([block(51),block(66)])['dominant'],['down'])
        self.assertEqual(contrast([block(51),block(49)])['dominant'],[])
        b=block(99);b['queue'],b['full']=b['full'],b['queue']
        self.assertEqual(contrast([block(70),b])['dominant'],[])
    def test_nested_io_charged_once_and_unrelated_wall_retained(self):
        n='model.layers.0.mlp.down_proj'
        row=[n,[10,100],[20,80],[24,42],[50,70]]
        part=partition([row],[n],['disk'],120)
        self.assertEqual(part,{'down.read':18,'down.upload':20,'down.acquire_other':22,
                               'down.other':30,'outside':30})
        with self.assertRaises(ValueError):partition([row],[n],['ram'],120)
        row[4]=[40,70]
        with self.assertRaises(ValueError):partition([row],[n],['disk'],120)

    def test_wrapper_preserves_values_and_observes_actual_calls(self):
        base=SimpleNamespace(reader=SimpleNamespace(load=lambda *a,**k:17),upload=lambda x:x+1)
        base.acquire=lambda n:base.upload(base.reader.load(n))
        e=SimpleNamespace(base=base,linear=lambda n:base.acquire(n)*2)
        c=attach(e,clock=iter(range(20)).__next__);name='model.layers.0.mlp.up_proj'
        self.assertEqual(e.linear(name),36)
        self.assertEqual(c,[[name,[0,7],[1,6],[2,3],[4,5]]])
        self.assertEqual(sum(partition(c,[name],['disk'],9).values()),9)
