import unittest


class FetchSplitTests(unittest.TestCase):
    def test_only_current_miss_can_overlap_its_base(self):
        from harpq.marian_fetch import same_layer_room
        # Each file read costs 20ns. The two measured base slots are 7 and
        # 60ns: the first cannot borrow otherwise unused time from the second.
        record=[5,115,204800,40960,120,140,10,2,150,153,11,2,154,158,165]
        short=[1,102,109,179,180,181,52,1,1]
        long=[1,49,109,179,180,181,52,1,1]
        phases=[[long]*6,[short,long,long,long,long,long]]
        bands=bytes([5]*12);tiers=bytes([0,2,2,2,2,2,0,0,1,2,2,2])
        files=[[record,record],[record],[],[],[],[]]
        self.assertEqual(same_layer_room(tiers,bands,phases,files),(2,40,67,27))
        with self.assertRaises(ValueError):same_layer_room(tiers,bands,phases,[*files[:-1],[record]])

    def test_control_counts_real_misses_without_any_timer_or_first_position(self):
        from harpq.marian_fetch import continuation_misses
        self.assertEqual(continuation_misses(bytes([0]*6+[0,0,1,2,0,1]+[2]*6)),3)
        self.assertEqual(continuation_misses(bytes([0]*6)),0)
        for tiers in (b'',bytes([0]*11),bytes([0]*7+[3]+[1]*4)):
            with self.assertRaises(ValueError):continuation_misses(tiers)

    def test_miss_witnesses_follow_the_six_layers_and_exclude_first_position(self):
        from harpq.marian_fetch import sentence_cost
        sample=[1,2,9,79,80,81,52,1,1]
        record=[5,15,204800,40960,20,40,10,2,50,53,11,2,54,58,65]
        phases=[[sample]*6]*2
        bands=bytes([5]*12);tiers=bytes([0,2,2,2,2,2,2,1,0,2,2,2])
        valid=[[record],[],[record],[],[],[]]
        self.assertEqual(sentence_cost(tiers,bands,phases,valid),(1,[20,7,25]))
        for invalid in ([[],[],[record],[],[],[]],[[record],[record],[record],[],[],[]]):
            with self.assertRaises(ValueError):sentence_cost(tiers,bands,phases,invalid)

    def test_auth_and_read_are_disjoint_and_wrong_ranges_and_stages_fail(self):
        from harpq.marian_fetch import split_cost
        record = [5, 15, 204800, 40960, 20, 40, 10, 2, 50, 53, 11, 2, 54, 58, 65]
        self.assertEqual(split_cost(5, (9, 79), 52, record), (20, 7, 25))
        for index, wrong in [(0,4),(2,0),(3,32768),(5,55),(6,11),(7,1),(10,12),(12,50)]:
            with self.subTest(index=index), self.assertRaises(ValueError):
                split_cost(5, (9,79), 52, record[:index]+[wrong]+record[index+1:])
        for bounds,ns in [((16,79),52),((9,62),52),((9,79),48),((9,79),72)]:
            with self.assertRaises(ValueError):split_cost(5,bounds,ns,record)

    def test_uncertain_target_when_mixed_or_perturbed(self):
        from harpq.marian_fetch import nominate
        self.assertEqual(nominate([[70,20,10],[60,30,10]],[.99,1.04]),'preadv')
        for rows,ratios in [([[40,35,25]]*2,[1,1]),([[70,20,10],[10,80,10]],[1,1]),
                            ([[50,50,0]]*2,[1,1]),([[70,20,10]]*2,[1,1.26])]:
            self.assertIsNone(nominate(rows,ratios))

    def test_probe_records_only_complete_real_fetch_and_propagates_exceptions(self):
        from harpq.marian_fetch import monitor, split_cost
        ticks=iter(range(100,1000))
        class Reader:
            def direct_read(self,fd,buf,offset):return len(buf)
            def body(self,blob,j,stage):
                if j==1:raise ValueError('corrupt frame')
                return blob
            def fetch(self,b):
                self.direct_read(3,bytes(40960),40960*b)
                for j in (2*b,2*b+1):self.body(b'frame',j,2)
                return b'body'
        r=Reader();records=monitor(r,lambda:next(ticks))
        self.assertEqual(r.fetch(3),b'body')
        self.assertEqual(split_cost(3,(80,130),8,records[0]),(1,2,5))
        with self.assertRaisesRegex(ValueError,'corrupt'):r.fetch(0)
        self.assertEqual(len(records),1)
