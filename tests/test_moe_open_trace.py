import unittest

from harpq.moe_open_trace import audit_reads


class OpeningTraceTests(unittest.TestCase):
    def test_positive_control_proves_complete_scans_and_catches_unrouted_or_residual_access(self):
        sizes={'attention':{'base.pack':69632,'refine-1.pack':4096,'boot.pack':0},
               'experts/expert-2':{'base.pack':4096}}
        def line(g,f,n,pos):
            return f'1948  pread64(7</m/{g}/{f}>, ""..., {n}, {pos}) = {n}'
        base=[line('attention','base.pack',65536,0),line('attention','base.pack',4096,65536),
              line('attention','refine-1.pack',4096,0)]
        meta=[line('attention','index.bin',304,0)]*2
        key=[line('attention','demand.sha256',172,0)]*2
        kw=dict(root='/m',sizes=sizes,opens={'attention':2,'experts/expert-2':0},
                tables={'attention':172,'experts/expert-2':172})
        self.assertEqual(audit_reads(meta+base*2,mode='extent',**kw)['pack_bytes'],147456)
        self.assertEqual(audit_reads(meta+key,mode='demand',**kw)['table_bytes'],344)
        for trace,mode in ((meta+base,'extent'),(meta+key+base[:1],'demand'),(meta+key[:-1],'demand'),
                (meta+key+[line('experts/expert-2','base.pack',4096,0)],'demand'),
                (meta+key+['101 mmap(NULL, 4096, PROT_READ, MAP_PRIVATE, 3</m/attention/base.pack>, 0) = 0x42'],'demand')):
            with self.assertRaises(ValueError):audit_reads(trace,mode=mode,**kw)
