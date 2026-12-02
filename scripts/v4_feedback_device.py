"""Full-metric V4 vector assignment on CUDA (encoder only, no runtime side table)."""
import torch


class Encoder:
    def __init__(self,h,cb):
        self.cb=cb.double()
        self.u=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True)
        # Vector j's metric after optimally eliminating all remaining coordinates.
        d=h.shape[0]//4
        diag=self.u.reshape(d,4,d,4).diagonal(dim1=0,dim2=2).permute(2,0,1).contiguous()
        self.inv=torch.linalg.inv(diag);self.wcb=self.cb@self.inv
        self.norm=self.wcb.square().sum(-1)

    def encode(self,w,scale,feedback):
        rows,dim=w.shape;work=w.double().clone();s=scale.double()
        ids=torch.empty((rows,dim//4),device=w.device,dtype=torch.uint8);loss=torch.zeros_like(work[:,0])
        for lo in range(0,dim,128):
            end=min(lo+128,dim);block=work[:,lo:end].contiguous();innovation=torch.empty_like(block)
            for pos in range(lo,end,4):
                j=pos//4;k=pos-lo;v=block[:,k:k+4];transformed=v@self.inv[j]
                # Divide the nearest-neighbor objective by positive scale. At
                # scale zero all words coincide: choose the lowest index.
                idx=(2*(transformed@self.wcb[j].T)-s[:,j,None]*self.norm[j]).argmax(1)
                idx=torch.where(s[:,j]>0,idx,0);ids[:,j]=idx
                if feedback:
                    err=transformed-(self.cb[idx]*s[:,j,None])@self.inv[j]
                    innovation[:,k:k+4]=err;loss+=err.square().sum(1)
                    if pos+4<end:block[:,k+4:]-=err@self.u[pos:pos+4,pos+4:end]
            if feedback and end<dim:work[:,end:]-=innovation@self.u[lo:end,end:]
        term=(self.cb[ids.long()]*s[:,:,None]).reshape(rows,dim)
        return ids,term,loss


class TileEncoder:
    def __init__(self,h,cb):
        self.tiles=[Encoder(h[j:j+128,j:j+128],cb) for j in range(0,len(h),128)]

    def encode(self,w,scale,feedback):
        parts=[enc.encode(w[:,128*j:128*j+128],scale[:,32*j:32*j+32],feedback)
               for j,enc in enumerate(self.tiles)]
        ids,terms,loss=zip(*parts,strict=True)
        return torch.cat(ids,1),torch.cat(terms,1),torch.stack(loss).sum(0)
