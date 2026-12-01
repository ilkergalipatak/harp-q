import unittest


class LayerReplayTests(unittest.TestCase):
    def test_active_layer_slots_reuse_addresses_but_never_alias_live_weights(self):
        from harpq.layer_replay import arenas
        sizes={f'model.layers.{i}.{j}':(j+1)*(1+i%2) for i in range(32) for j in range(7)}
        layers,capacity=arenas(sizes)
        self.assertEqual(capacity,56)
        for i,slots in enumerate(layers):
            off=0
            for n,(tier,start,size) in slots.items():
                self.assertEqual((tier,start,size),('gpu',off,sizes[n]))
                off+=size
            self.assertLessEqual(off,capacity)
        with self.assertRaises(ValueError):arenas(dict(list(sizes.items())[:-1]))

    def test_one_disk_visit_then_48_gpu_hits_in_original_shape_and_order(self):
        from harpq.layer_replay import verify_visits, chunks
        self.assertEqual(chunks(),[(0,16)]+[(k,1) for k in range(16,64)])
        cold=[[str(i),3,60+i,44+i] for i in range(7)]
        hit=[[n,d,0,0] for n,d,_,_ in cold]
        rows=[[cold,['disk']*7]]+[[hit,['gpu']*7] for _ in range(48)]
        self.assertEqual(verify_visits(rows,cold),[441,329])
        for wrong in ([hit,['ram']*7],[hit[::-1],['gpu']*7],[cold,['gpu']*7]):
            with self.assertRaises(ValueError):verify_visits(rows[:-1]+[wrong],cold)
        with self.assertRaises(ValueError):verify_visits(rows[:-1],cold)
