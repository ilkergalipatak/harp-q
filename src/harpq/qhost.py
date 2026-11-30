"""Untimed FP32 boundary capture for the isolated host-dot experiment."""
import numpy as np

def host_bill(warm,original,count,replaced):
    n=32*int(warm)
    if count!=n or replaced!=1497366528*int(warm) or original[1]<replaced:
        raise ValueError("unaccounted host-down placement")
    return [original[0],original[1]-replaced],[n*14336*4,n*4096*4]

class DownWitness:
    def __init__(self,layers,cols,rows):
        self.layers,self.cols,self.rows=layers,cols,rows
        self.inputs=[];self.outputs=[]

    def add(self,layer,x,y):
        if (layer!=len(self.inputs)%self.layers or x.shape!=(self.cols,) or y.shape!=(self.rows,)
            or any(z.dtype!=np.float32 or not np.isfinite(z).all() for z in (x,y))):
            raise ValueError("invalid down projection witness")
        self.inputs.append(x.copy());self.outputs.append(y.copy())

    def finish(self,steps):
        if steps<=0 or len(self.inputs)!=steps*self.layers:raise ValueError("incomplete projection capture")
        return (np.stack(self.inputs).reshape(steps,self.layers,self.cols),
                np.stack(self.outputs).reshape(steps,self.layers,self.rows))
