"""Optional torch bridge integration check. Use actual CUDA; never emulate on CPU."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from harpq.chunk_container import write_chunked_container
from harpq.quantization import dequantize_prefix, quantize_progressive
from harpq.torch_projection import ProjectionSession


def check(lib,compact):
    rng = np.random.default_rng(2048)
    data = {name: quantize_progressive(rng.normal(size=(128, width)).astype('f4'))
            for name, width in [('small',128), ('medium',256), ('large',384)]}
    xs = {name: rng.normal(size=q.original_shape[1]).astype('f4') for name,q in data.items()}
    slot = 256 << 10
    with TemporaryDirectory() as temp, torch.inference_mode():
        root = Path(temp)/'fixture'
        write_chunked_container(root, data)
        for missing in (False,True):
            if missing:
                # Only rename a generated fixture pack, after closing its first session.
                (root/'refine-1.pack').rename(root/'saved-refine-1')
            with ProjectionSession(lib,root,slot,slot,selective_base=True,compact_ram=compact) as sess:
                for prefix in (1,2,3,4):
                    for name,q in data.items():
                        x = torch.from_numpy(xs[name]).cuda()
                        y,c = sess.project(name,x,128,prefix)
                        p = 1 if missing else prefix
                        gold = dequantize_prefix(q,p) @ xs[name]
                        np.testing.assert_allclose(y.cpu().numpy(),gold,rtol=2e-4,atol=2e-4)
                        if ((c['effective'],bool(c['stop']),c['requests'],c['chunks']) !=
                                (p,missing and prefix>1,p,p)
                                or (c['gpu_hits'],c['ram_hits']) !=
                                (int(prefix>1 and name=='large'),int(prefix>1 and
                                 (name=='medium' or (compact and name=='small'))))
                                or c['gpu_evictions'] or c['ram_evictions']
                                or c['activation_h2d'] or c['activation_d2h']):
                            raise ValueError(f'unexpected selective execution for {name}, prefix={prefix}: {c}')
    print('24 projections, compact RAM =',compact,'; all prefixes; missing refinement retains base')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('library',type=Path)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        print('SKIP: actual CUDA required for selective residency'); raise SystemExit(77)
    check(args.library,False)
    check(args.library,True)
