import unittest


class WarmOwnershipTest(unittest.TestCase):
    def test_counts_only_pages_fully_inside_disjoint_owned_payloads(self):
        from harpq.warm_ownership import interior
        self.assertEqual(interior([(1,12288),(16384,4096)],4096),
                         [(4096,8192),(16384,4096)])
        for spans in ([(1,4096),(4,8192)],[(0,9)],[(100,0)]):
            with self.assertRaises(ValueError): interior(spans,4096)

    def test_interventions_are_separated_and_no_total_copy_bytes_counted_as_rss(self):
        from harpq.warm_ownership import release_deltas
        rows=[dict(phase=n,anon=a,ram_bytes=r) for n,a,r in
              [('verified-8',150,50),('trim-live',130,50),('drop-cache',100,0),('trim-empty',80,0)]]
        self.assertEqual(release_deltas(rows),dict(live_trim=20,drop=30,after_drop_trim=20))
        rows[1]['ram_bytes']=40
        with self.assertRaises(ValueError): release_deltas(rows)

    def test_hotspots_are_adjacent_not_double_counted_nested_calls(self):
        from harpq.warm_runtime_attribution import transitions
        rows=[dict(label=l,anon=a,ram=0,heap=a+1,modules={},libs=[]) for l,a in
              [('built',10),('before:block',11),('after:q',60),('after:block',59)]]
        v=transitions(rows)
        self.assertEqual(v[0]['end'],'after:q')
        self.assertEqual(v[0]['anon'],49)
        self.assertEqual(sum(x['anon'] for x in v),49)
        rows[1]['ram']=1
        with self.assertRaises(ValueError): transitions(rows)
