import unittest


class ElasticHostTest(unittest.TestCase):
    def test_admission_samples_once_replays_and_never_aliases_mutable_scratch(self):
        from harpq.elastic_host import ElasticHost,replay
        charges=iter([81,85]);data=bytearray(b'abcd');reads=[]
        def read(n):
            reads.append(n);return memoryview(data)
        c=ElasticHost({'a':4,'b':7},100,15,'adaptive',lambda:next(charges))
        self.assertEqual(c.get('a',read),b'abcd')  # 81+4+15 exactly fits
        data[:]=b'xxxx';self.assertEqual(c.get('a',read),b'abcd')
        data.extend(b'yyy')
        self.assertEqual(bytes(c.get('b',read)),b'xxxxyyy');self.assertEqual(bytes(c.get('b',read)),b'xxxxyyy')
        self.assertEqual((reads,c.bytes,c.hits,c.hit_bytes),(['a','b','b'],4,1,4))
        self.assertEqual(replay(c.plan,c.trace,100,15,'adaptive'),{'a':4})
        bad=[[*r] for r in c.trace];bad[-1][-1]=True
        with self.assertRaises(ValueError):replay(c.plan,bad,100,15,'adaptive')
        c.clear();self.assertFalse(c.values or c.trace)

    def test_missing_or_bad_extent_never_admitted_even_if_room_exists(self):
        from harpq.elastic_host import ElasticHost
        for mode in ('all','none','adaptive'):
            c=ElasticHost({'one':4},100,10,mode,lambda:10)
            with self.assertRaises(ValueError):c.get('one',lambda _:b'a')
            self.assertFalse(c.trace or c.values)
            with self.assertRaises(OSError):c.get('one',lambda _:(_ for _ in ()).throw(OSError('read')))
            self.assertFalse(c.trace or c.values)

    def test_physical_bill_changes_by_eight_reuses_not_by_prefill_or_h2d(self):
        from harpq.elastic_bill import bill
        full=bill(400490496,29)
        self.assertEqual(full,(23234347008,5888,26438270976))
        n=bill(0,0)
        self.assertEqual(n,(full[0]+8*400490496,full[1]+8*29,full[2]))
        for x in [(-1,0),(1,0),(0,1),(400490497,29)]:
            with self.assertRaises(ValueError):bill(*x)
