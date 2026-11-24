"""GPU regression for the oracle slab; no downloaded models or CPU fallback."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from harpq.chunk_container import write_chunked_container
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.oracle_weights import PackedOracleWeights
from harpq.oracle_linear import OneMatrixOracle


def main():
    rng = np.random.default_rng(501)
    matrices = {n:quantize_progressive(rng.normal(size=s).astype('f4'))
                for n,s in [('a',(513,129)),('b',(8,512))]}
    shapes = {n:q.original_shape for n,q in matrices.items()}
    with tempfile.TemporaryDirectory() as tmp, torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        path = Path(tmp)/'weights'
        write_chunked_container(path,matrices,max_packet_bytes=8192)
        source = PackedOracleWeights(path,shapes)
        oracle = OneMatrixOracle(source)
        assert oracle.weight_buffer.nbytes == source.max_dense_bytes
        pointer = oracle.weight_buffer.data_ptr()
        for prefix in (1,4,3,2):
            for name,matrix in matrices.items():
                x = torch.from_numpy(rng.normal(size=(1,1,shapes[name][1])).astype('f4')).cuda()
                expected = torch.nn.functional.linear(x,torch.from_numpy(dequantize_prefix(matrix,prefix)).cuda())
                got = oracle.linear(name,x,prefix)
                torch.testing.assert_close(got,expected,atol=0,rtol=0)
                assert pointer == oracle.weight_buffer.data_ptr()
        with torch.cuda.stream(torch.cuda.Stream()):
            try: oracle.linear('b',x,2)
            except RuntimeError: pass
            else: raise AssertionError('shared slab accepted a different consumer stream')
    print('one CUDA weight allocation reused; 8/8 FP32 projections bitwise identical')


if __name__=='__main__': main()
