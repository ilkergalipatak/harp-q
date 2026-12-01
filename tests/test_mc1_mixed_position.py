import unittest


class MixedPosition(unittest.TestCase):
    def test_evidence_requires_real_q_and_key_lengths_at_every_layer(self):
        from harpq.mc1_mixed_position import check_layers
        rows=[[[1,17,18],[16,0,16]] for _ in range(32)]
        check_layers(rows,[1,16],[18,16])
        for bad in (rows[:-1],rows[:-1]+[[[1,17,18],[16,0,18]]],rows[:-1]+[[[16,2,18],[16,0,16]]]):
            with self.assertRaises(ValueError):check_layers(bad,[1,16],[18,16])

    def test_parent_rejects_catchup_events_as_mixed(self):
        from harpq.mc1_delayed import frame,ack,verify
        from harpq.two_ready import encode_pair
        a,b=list(range(16)),list(range(20,36));wire=encode_pair([a,b])
        labels=[ack(0,a),'READY','TOKEN 0 0 30','TOKEN 0 1 31',ack(1,b),
                'TOKEN 0 2 32','TOKEN 1 0 40','TOKEN 0 3 33','TOKEN 1 1 41','TOKEN 1 2 42','TOKEN 1 3 43']
        raw=dict(request=wire,launch=0,rc=0,writes=[[frame(0,a),1,2],[frame(1,b),42,43]],
                 events=[[f'{s} {10*i+9}',10*i+10] for i,s in enumerate(labels)])
        self.assertTrue(verify(raw,wire,'paired',mixed=True)['mixed'])
        with self.assertRaises(ValueError):verify(raw,wire,'paired')
        from harpq.mc1_late_clock import timing
        t=timing(raw,wire,'paired',mixed=True)
        self.assertEqual((t['ttft_ns'],t['completion_ns'],t['first_lane_stall_ns']),([10,28],[60,68],20))

    def test_second_write_is_still_required_but_catch_up_is_not(self):
        from harpq.mc1_mixed_position import MixedPosition
        m=MixedPosition(list(range(16)))
        self.assertIsNone(m.prompts[1]);m.accept(0,39);m.accept(0,40)
        with self.assertRaises(ValueError):m.next('paired')
        m.admit(list(range(20,36)))
        states=[]
        while batch:=m.next('paired'):
            states.append([(i,len(v),len(m.tokens[i])) for i,v in batch])
            for i,_ in batch:m.accept(i,41+i)
        self.assertEqual(states,[[(0,1,2),(1,16,0)],[(0,1,3),(1,1,1)],[(1,1,2)],[(1,1,3)]])
