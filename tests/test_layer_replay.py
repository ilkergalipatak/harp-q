import unittest

from harpq.layer_replay import replication_jobs, require_exact_qualification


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


class ReplicationAdmission(unittest.TestCase):
    def test_marian_two_thread_environment_cannot_launch_a_mistral_replication(self):
        from harpq.layer_replay import verify_replication_env
        env=dict(OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',OPENBLAS_NUM_THREADS='1',
                 CUBLAS_WORKSPACE_CONFIG=':4096:8')
        verify_replication_env(env)
        for changed in [dict(env,OMP_NUM_THREADS='2'),dict(env,MKL_NUM_THREADS='2'),
                        dict(env,OPENBLAS_NUM_THREADS='8'),dict(env,CUBLAS_WORKSPACE_CONFIG='')]:
            with self.assertRaises(ValueError):verify_replication_env(changed)

    def test_eight_named_origins_in_original_order_without_oracle_jobs(self):
        self.assertEqual(replication_jobs(),[('wiki',64),('play',64),('play',192),('wiki',192),
                                             ('wiki',320),('play',320),('play',448),('wiki',448)])

    def test_dense_failure_does_not_mask_online_pass_or_allow_partial_rows(self):
        cells={f'g{g}-block-{k}':dict(online_score_bits=True,online_rank_bits=True)
               for g in (2,4) for k in ('play','wiki')}
        cells.update({f'g4-reverse-{k}':{} for k in ('wiki','play')})
        r=dict(online_exact=True,online_equivalence=True,causal_prefix={'wiki':True,'play':True},
               cross_budget={'wiki':True,'play':True},periods=cells,dense_quality_pass=False)
        require_exact_qualification(r)
        for bad in [dict(r,online_exact=False),dict(r,cross_budget={'wiki':True}),
                    dict(r,periods=dict(cells,unexpected={})),
                    dict(r,periods=dict(cells,**{'g2-block-wiki':dict(online_score_bits=False,online_rank_bits=True)}))]:
            with self.assertRaises(ValueError):require_exact_qualification(bad)
