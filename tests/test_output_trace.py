from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_output_trace import check_trace


class OutputTraceTests(unittest.TestCase):
    def test_only_two_direct_opens_header_rows_then_all_weight_slabs_in_order(self):
        def op(name):return f'12 openat(AT_FDCWD, "/tmp/{name}", O_RDONLY|O_DIRECT|O_CLOEXEC) = 4</tmp/{name}>'
        def rd(name,n,offset):
            return f'12 preadv2(4</tmp/{name}>, [{{iov_base="...", iov_len={n}}}], 1, {offset}, 0) = {n}'
        e='model.embed_tokens.weight.safetensors';h='head.safetensors'
        opening=[op(e),op(h),rd(h,4096,0)]
        check_trace('\n'.join(opening),False)
        reads=[rd(e,20480,i) for i in (16384,5718016,6799360,118161408)]
        full=opening+reads+[rd(h,1048576,4096+i*1048576) for i in range(250)]
        check_trace('\n'.join(full),True)
        for lines,ok in [(opening+[reads[0]],False),(full[:-1],True),(full[:-1]+full[-2:-1],True),
                         ([opening[0].replace('|O_DIRECT','')]+full[1:],True),
                         (full+[op('lm_head.weight.safetensors')],True)]:
            with self.assertRaises(ValueError):check_trace('\n'.join(lines),ok)
