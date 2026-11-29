"""Required GPU differential for the native HQRA fused projection; fails rather than skips."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from harpq.anchor_packets import encode_stripe,decode_stripe
from harpq.integrity import sha256_file
from harpq import mixtral_wsl as wsl
from screen_mistral_gram import GPU
from anchor_device import Fused


@torch.inference_mode()
def run(a):
    wsl.check_idle(GPU);wsl.verify_cuda_mask(GPU)
    rng=np.random.default_rng(620308);w=rng.standard_normal((256,384),dtype='f4')*.1
    w[0]=0;w[127,128:256]*=4;parts=[encode_stripe(s) for s in np.split(w,2)]
    op=Fused(a.lib);proof=[]
    for d in range(1,5):
        data=b''.join(s[i] for i in range(d) for s in parts)
        compact=torch.from_numpy(np.frombuffer(data,'u1').copy()).cuda()
        ref=np.vstack([decode_stripe(s[:d],384) for s in parts])
        for count in [1,4]:
            x=rng.standard_normal((1,count,384),dtype='f4');device=torch.from_numpy(x).cuda()
            got=op(compact,device,256,384,d).cpu().numpy();gold=x@ref.T
            np.testing.assert_allclose(got,gold,atol=.0002,rtol=.0001)
            proof.append(dict(depth=d,tokens=count,max_error=float(np.max(abs(got-gold)))))
    print(json.dumps(dict(library=sha256_file(a.lib),gpu=GPU,rows=proof),sort_keys=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('lib',type=Path)
    with wsl.gpu_lock(GPU):run(p.parse_args())
