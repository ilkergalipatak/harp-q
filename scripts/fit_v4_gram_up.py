"""Collect unlabeled metrics on the baseline's own up-projection inputs."""
import argparse
from pathlib import Path
import numpy as np
from harpq import mixtral_wsl as wsl
from harpq.block_codec_fit import INPUT
from harpq.conditional_up import VBANK
from harpq.integrity import sha256_file
from harpq.v4_gram_up import metric
from harpq.w4_activation import CATALOG
from qgroup_study import GPU
from score_ffn_floor import run
from score_split_purchase import network


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('inputs','pack','shared','lib','fit','out','bank','side','maps','vbank'):p.add_argument(k,type=Path)
    a=p.parse_args();a.vpin=VBANK;a.pin=CATALOG;a.phase='gram-fit'
    class Fit(network(a,('base',),{'base':((20,60,12,0),True)},group_width=128)):
        def __init__(self):
            super().__init__();self.extra_receipt['grams']={}
        def linear(self,n,x,k):
            if n.endswith('up_proj'):
                if x.shape!=(32,64,4096):raise ValueError('wrong fit geometry')
                mat=x.detach().reshape(2048,4096).cpu().numpy();g=metric(mat)
                # Independent selected-block covariance using the original activation matrix.
                trace=np.square(mat,dtype='f8').mean();i=int(n.split('.')[2]);j=(31*i+7)%1024
                y=mat[:,4*j:4*j+4].astype('f8')
                if not np.allclose(g[j],.9*(y.T@y)/(2048*trace)+.1*np.eye(4),rtol=1e-6,atol=1e-7):
                    raise ValueError('covariance witness mismatch')
                f=a.out/f'L{i:02d}.gram'
                with f.open('xb') as fd:g.tofile(fd)
                self.extra_receipt['grams'][n]=sha256_file(f)
            return super().linear(n,x,k)
    with wsl.gpu_lock(GPU):run(a,Fit,('base',),lambda d:d['format']=='B1-T1-ACT-1',input_pin=INPUT,input_rows=32)
