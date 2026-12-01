import copy
import unittest

from harpq.marian_full_stream import inspect_case, full_decision, blind_sources
from harpq.marian_band_cache import receipt, FRAME_PAIR, CODE
from harpq.marian_encoder_stream import layout, shapes


class FullTranslation(unittest.TestCase):
    def setUp(self):
        n, b = layout(shapes())[1:]
        self.blocks = [[i,b,n] for i in range(6)]
        bands = bytes(range(6))
        self.row = dict(src=[123,0], ids=[0], capped=False, scores=['ab'*32],
                        hidden='ef'*32, bands=bands.hex(), kv_steps=1,
                        **receipt(bands, [(0,i*FRAME_PAIR,FRAME_PAIR,CODE) for i in bands]))
        self.flow = dict(encode=self.blocks, decode=[], arena_after=0,
                         guest_encode=6*b, guest_decode=6*FRAME_PAIR)

    def test_ordered_reads_and_gpu_resident_decode(self):
        inspect_case(self.row,self.flow,[123,0],True)
        for change in [dict(decode=self.blocks[:1]),dict(encode=self.blocks[::-1]),
                       dict(guest_encode=0),dict(arena_after=1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect_case(self.row, {**self.flow,**change},[123,0],True)

    def test_confirmed_ram_hit_removes_file_bytes_but_not_device_upload(self):
        blocks=[list(v) for v in self.blocks];blocks[2][1]=0
        flow={**self.flow,'encode':blocks,'guest_encode':sum(x[1] for x in blocks)}
        inspect_case(self.row,flow,[123,0],True,ram_hits=(2,))
        for hits in [(),(1,),(2,2),(2,7)]:
            with self.assertRaises(ValueError):inspect_case(self.row,flow,[123,0],True,ram_hits=hits)
        blocks[2][2]=0
        with self.assertRaises(ValueError):inspect_case(self.row,flow,[123,0],True,ram_hits=(2,))

    def test_independent_decoder_receipt_and_scores(self):
        for change in [dict(scores=[]),dict(ranges_sha='01'*32),dict(sources='02'*6),
                       dict(file_h2d=[0,0]),dict(kv_steps=0),dict(capped=True)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                inspect_case({**self.row,**change},self.flow,[123,0],True)

    def test_gpu_hit_is_neither_a_host_check_nor_a_copy(self):
        blocks=copy.deepcopy(self.blocks);blocks[1][1:]=[0,0]
        flow={**self.flow,'encode':blocks}
        inspect_case(self.row,flow,[123,0],True,gpu_hits=(1,))
        for ram,gpu in [((1,),(1,)),((),()),((),(2,)),((),(1,1))]:
            with self.assertRaises(ValueError):
                inspect_case(self.row,flow,[123,0],True,ram_hits=ram,gpu_hits=gpu)

    def test_memory_and_equivalence_are_independent_requirements(self):
        changed=copy.deepcopy(self.row);changed['scores']=['bb'*32]
        for other,delta,ok in [(self.row,48<<20,True),(changed,50<<20,False),
                               (self.row,(48<<20)-1,False)]:
            self.assertEqual(full_decision([self.row],[other],100<<20,(100<<20)-delta)['advance'],ok)

    def test_wmt_view_is_source_only_and_complete(self):
        rows=[dict(id=i,src=[100+i,0]) for i in range(256)]
        self.assertEqual(blind_sources(rows),[r['src'] for r in rows])
        for bad in [rows[1:],rows[:255]+rows[:1],rows[:255]+[dict(rows[-1],tgt=[0])],
                    rows[:255]+[dict(rows[-1],src=[])]]:
            with self.assertRaises(ValueError):blind_sources(bad)
