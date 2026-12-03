import unittest


class DriverContract(unittest.TestCase):
    def test_only_registered_read_and_unused_scratch_parameter(self):
        from harpq.sealed_first import check_abi
        ptx='.visible .entry emit(\n'+',\n'.join('.param .u64 .ptr .global .align 1 emit_param_'+str(i) for i in range(3))+'\n)\n.reqntid 128, 1, 1\n{\nret;\n}'
        check_abi(ptx,4,0)
        for text,warps,shared in ((ptx.replace('ret;','ld.param.u64 %rd1, [emit_param_2];'),4,0),
                                  (ptx,8,0),(ptx,4,1),(ptx.replace('emit_param_1','x'),4,0)):
            with self.assertRaises(ValueError):check_abi(text,warps,shared)
