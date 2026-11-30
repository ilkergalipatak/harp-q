"""Static competitor: the one known residual is folded before the weight upload."""
from hashlib import sha256
import torch
import torch.nn.functional as F

from harpq.marian_bands import StageBands
from harpq.marian_static import fold_band


class FoldedProjection(torch.nn.Module):
    def __init__(self,pack,layer,bias,seal,band,checksum):
        super().__init__()
        reader=StageBands(pack,layer,seal["frames"][layer],checksum=checksum)
        matrix,extents=fold_band(reader,band)
        self.bias=bias
        host=torch.from_numpy(matrix)
        dst=host.to(device="cuda",non_blocking=False)
        if dst.get_device()!=0 or dst.dtype!=torch.float32 or dst.shape!=(512,2048):
            raise ValueError("wrong static weight upload")
        self.register_buffer("weight",dst)
        self.ptr=dst.data_ptr()
        self.admission=dict(layer=layer,band=band,extent=extents,matrix_sha=sha256(matrix).hexdigest(),
                            matrix_h2d=dst.nbytes)
        self.calls=0
        # Neither reader, scale table, CPU weights nor a code cache remains here.

    def forward(self,x):
        if x.shape!=(1,1,2048) or x.device!=self.weight.device or self.ptr!=self.weight.data_ptr():
            raise ValueError("unexpected input or replaced admitted weight")
        self.calls+=1
        return F.linear(x,self.weight,self.bias)
