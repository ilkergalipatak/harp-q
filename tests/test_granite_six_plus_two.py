import unittest
import numpy as np
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from harpq.granite_flat_control import encode
from harpq.granite_six_plus_two import split_w8,join_w8,projection_traffic
from harpq.integrity import crc32c


class TwoLevelControl(unittest.TestCase):
    def test_reopened_bytes_bound_to_expert_parent_and_independent_images(self):
        from granite_six_plus_two import section_record,verify_pair
        rng=np.random.default_rng(469);shapes=((128,128),(128,256))
        flat={};hi=[];lo=[]
        for part,shape in zip(('input','output'),shapes):
            w=rng.normal(size=shape).astype('f4');a,b=split_w8(encode(w,8),shape);hi.append(a);lo.append(b)
            flat[part]={str(width):[len(s),sha256(s).hexdigest(),crc32c(s)]
                        for width in (6,8) for s in (encode(w,width),)}
        sections=list(map(b''.join,(hi,lo)));records=[];parent=bytes(32)
        for i,section in enumerate(sections):
            rec,parent=section_record(1,3,i,section,crc32c,parent);records.append(rec)
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'pair';good=b''.join(sections);p.write_bytes(good)
            got=verify_pair(p,1,3,shapes,records,flat,crc32c)
            self.assertEqual(got['output']['8'],flat['output']['8'][1])
            with self.assertRaises(ValueError):verify_pair(p,1,4,shapes,records,flat,crc32c)
            with self.assertRaises(ValueError):verify_pair(p,1,3,shapes,records,dict(flat,input=flat['output']),crc32c)
            for bad in (good[:-1],good+b'!',good[:-1]+bytes([good[-1]^1])):
                p.write_bytes(bad)
                with self.assertRaises(ValueError):verify_pair(p,1,3,shapes,records,flat,crc32c)
    def test_tape_recomputes_selection_width_residence_and_request_resets(self):
        from harpq.granite_six_plus_two import tape
        order=np.tile(np.array([5,1,2,3,4,0,6,7]),(2,2,1,1));slots=np.zeros((1,32),int)
        slots[0,5]=1;slots[0,1]=2
        raw=tape(order,slots)
        self.assertEqual(raw.shape,(2,2,1,8,2,8))
        self.assertEqual(raw[0,1,0,1,0].tolist(),[0,1,0,4,4,262144,1114112,2])
        self.assertEqual(raw[0,1,0,5,0].tolist(),[0,5,0,4,4,262144,262144,1])
        self.assertEqual(raw[1,0,0,5,1].tolist(),[0,5,1,4,4,557056,557056,0])
        bad=order.copy();bad[0,0,0,0]=1
        with self.assertRaises(ValueError):tape(bad,slots)
    def test_every_signed_code_and_scale_word_roundtrips(self):
        shape=(128,128);n=128**2;scales=np.arange(n//32,dtype='<u2').tobytes()
        codes=np.tile(np.arange(256,dtype='u1'),n//256).tobytes()
        base,tail=split_w8(scales+codes,shape)
        self.assertEqual(base[:len(scales)],scales)
        self.assertEqual(tail,bytes([0xe4])*(n//4))
        self.assertEqual(join_w8(base,tail,shape),scales+codes)
        w=np.random.default_rng(167).standard_normal(shape).astype('f4');w[1,:32]=-0.
        base,tail=split_w8(encode(w,8),shape)
        self.assertEqual(base,encode(w,6));self.assertEqual(join_w8(base,tail,shape),encode(w,8))
        for b,t in ((base[:-1],tail),(base,tail+b'x')):
            with self.assertRaises(ValueError):join_w8(b,t,shape)
        with self.assertRaises(ValueError):split_w8(encode(w,8)[:-1],shape)

    def test_warm_ram_and_gpu_differ_only_in_dma(self):
        base=851968;tail=262144
        for bits,expected in [(6,[(base,base),(0,0),(0,base)]),
                              (8,[(base+tail,base+tail),(tail,tail),(tail,base+tail)])]:
            self.assertEqual([projection_traffic((1024,1024),bits,t) for t in range(3)],expected)
        for bits,tier in ((4,0),(8,3)):
            with self.assertRaises(ValueError):projection_traffic((1024,512),bits,tier)
