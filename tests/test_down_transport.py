import random
import unittest


class DownTransport(unittest.TestCase):
    def test_project_clock_includes_detached_pages_and_checks_every_digest(self):
        from harpq.down_transport import clock_order,project_rounds
        from copy import deepcopy
        expected=dict(raw=50,wire=43,pages=12,digest='a'*64)
        def record(v):
            return [v,expected[v]+12,'a'*64,10 if v=='raw' else 8,20 if v=='raw' else 21]
        trials=[[record(v) for v in clock_order(2,i)] for i in range(4)]
        self.assertEqual(project_rounds(trials,expected,2)[0],{'raw':[10,20],'wire':[8,21]})
        for index,bad in [(1,50),(2,'b'*64),(3,20),(4,0)]:
            altered=deepcopy(trials);altered[2][1][index]=bad
            with self.assertRaises(ValueError):project_rounds(altered,expected,2)
        with self.assertRaises(ValueError):project_rounds(trials,expected,4)

    def test_operator_clock_requires_each_complete_paired_round_to_win(self):
        from harpq.down_transport import clock_order,paired_sums
        self.assertEqual([clock_order(2,i)[0] for i in range(4)],['raw','wire','wire','raw'])
        self.assertEqual([clock_order(4,i)[0] for i in range(4)],['wire','raw','raw','wire'])
        rows={str(k):[{v:[5,10 if v=='raw' else 9] for v in clock_order(2,i)}
                      for i in range(4)] for k in range(7)}
        self.assertTrue(paired_sums(rows,2)['advance'])
        rows['6'][0]['wire']=[5,16]
        self.assertFalse(paired_sums(rows,2)['advance'])
        with self.assertRaises(ValueError):paired_sums(rows,4)

    def test_wire_upload_has_an_end_offset_and_charges_it(self):
        from harpq.down_transport import BLOCK,stage_upload,measure_stage
        body=b'aa'*BLOCK+b'end'
        blob,offsets=stage_upload(body)
        self.assertEqual((offsets[0],offsets[-1],len(offsets)),(0,len(blob),4))
        self.assertTrue(all(a<b for a,b in zip(offsets,offsets[1:])))
        self.assertEqual(len(blob),measure_stage(body)['wire'])

    def test_base_reader_authenticates_mc1_name_without_fetching_the_residual(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from harpq.anchor_packets import frame,frame_size,length
        from harpq.integrity import crc32c
        from harpq.down_transport import measure_stage,measure_bases
        n='model.layers.0.mlp.down_proj';wire='MC1-'+n;cols=128
        payload=bytes(length(cols,0))
        packet=frame(wire,0,cols,0,bytes(32),payload)
        meta=dict(shape=[128,cols],size=[frame_size(cols,i) for i in range(4)],
                  sha=[hashlib.sha256(packet).hexdigest()]+['0'*64]*3)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/(wire+'.0')).write_bytes(packet)
            (root/(wire+'.1')).write_bytes(b'not part of this transfer')
            self.assertEqual(measure_bases(root,{n:meta},True,crc32c,direct=False),{n:measure_stage(payload)})
            (root/(wire+'.0')).write_bytes(packet[:-1]+b'x')
            with self.assertRaises(ValueError):measure_bases(root,{n:meta},True,crc32c,direct=False)

    def test_base_only_bill_does_not_credit_gpu_hits_or_other_traffic(self):
        from harpq.down_transport import base_bill
        stages={'a.up_proj':dict(plain=50,wire=15),'b.up_proj':dict(plain=30,wire=31),
                'c.down_proj':dict(plain=20,wire=9)}
        result=base_bill(stages,{'a.up_proj'},200)
        self.assertEqual((result['plain'],result['wire'],result['unchanged'],result['modeled']),
                         (50,40,150,190))
        self.assertEqual(result['families']['up_proj'],dict(sent=1,plain=30,wire=31))
        self.assertTrue(result['advance'])
        self.assertFalse(base_bill(stages,{'a.up_proj'},201)['advance'])
        with self.assertRaises(ValueError):base_bill(stages,{'unknown'},200)
        with self.assertRaises(ValueError):base_bill(stages,set(),99)

    def test_block_records_charge_both_modes_and_short_tail(self):
        from harpq.down_transport import BLOCK,measure_stage
        noise=random.Random(816).randbytes(BLOCK)
        raw=noise+bytes(BLOCK)+b'x'
        got=measure_stage(raw)
        import zlib
        expect=BLOCK+len(zlib.compress(bytes(BLOCK),1))+1+12
        self.assertEqual((got['wire'],got['raw_blocks'],got['blocks'],got['plain']),
                         (expect,2,3,len(raw)))
        self.assertEqual(measure_stage(memoryview(raw)),got)
        with self.assertRaises(ValueError):measure_stage(b'')

    def test_headroom_counts_only_nonresident_down_bytes(self):
        from harpq.down_transport import counterfactual
        rows={'a':[dict(plain=100,wire=50)],'b':[dict(plain=50,wire=49)]}
        self.assertEqual(counterfactual(rows,{'a'},200)['saved'],1)
        self.assertFalse(counterfactual(rows,{'a'},200)['advance'])
        rows['b'][0]['wire']=40
        self.assertTrue(counterfactual(rows,{'a'},200)['advance'])
        rows['b'][0]['wire']=51
        self.assertEqual(counterfactual(rows,{'a'},200)['saved'],-1)
