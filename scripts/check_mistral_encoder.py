"""Frozen real-CUDA checks for the offline Mistral packet preparation path."""
import argparse
from pathlib import Path
import numpy as np
import torch
from harpq.integrity import crc32c
from harpq.quantization import quantize_progressive
from harpq.mistral_packing import native_checksum, quantize_aligned


def main():
    p=argparse.ArgumentParser(); p.add_argument('lib',type=Path); a=p.parse_args()
    crc=native_checksum(a.lib)
    rng=np.random.default_rng(47104)
    for size in (0,1,127,4096,262144):
        data=rng.bytes(size)
        assert crc(data)==crc32c(data)
    for shape in ((128,128),(384,256)):
        x=torch.from_numpy(rng.normal(size=shape).astype('f4')).to(torch.bfloat16)
        x[0].zero_()
        actual=quantize_aligned(x)
        expected=quantize_progressive(x.float().numpy())
        for aa,bb in zip(actual.stages,expected.stages,strict=True):
            np.testing.assert_array_equal(aa.packed_codes,bb.packed_codes)
            np.testing.assert_array_equal(aa.scales.view('u2'),bb.scales.view('u2'))
    print('4 stages bitwise equal to NumPy on both aligned fixtures; 5 CRC lengths passed')


if __name__=='__main__': main()
