"""Packed CUDA arithmetic for the two-prefix Mistral quality experiment only."""
import torch as t


def half(x):
 a=x[:,0].int()+256*x[:,1].int();e=(a>>10)&31;m=a&1023;f=t.ldexp(t.where(e>0,m+1024,m).float(),t.where(e>0,e-25,-24));return t.where(a>=32768,-f,f)[:,None]
def q2(x):
 x=x.reshape(-1,84);s=x[:,:16];q=x[:,16:80].reshape(-1,2,1,32);q=((q>>t.arange(0,8,2,device=x.device,dtype=t.uint8).view(1,1,4,1))&3).reshape(-1,16,16)
 return (((half(x[:,80:82])*(s&15))[:,:,None]*q)-(half(x[:,82:84])*(s>>4))[:,:,None]).reshape(-1,4096)
def unpack(a):
 a=a.reshape(-1,64);return t.stack((a&51,(a>>2)&51),dim=2).reshape(-1,128)
def split(a,c=None):
 a=a.reshape(-1,163840);meta=a[:,:32768].reshape(-1,16);z=unpack(a[:,32768:])<<2;z=z|(17 if c is None else unpack(c))
 s,m,b=meta[:,4:8],meta[:,8:12],meta[:,12:16];sc=t.cat((s&63,(b&15)|((s>>2)&48)),1);mn=t.cat((m&63,(b>>4)|((m>>2)&48)),1)
 qq=((z.reshape(-1,4,1,32)>>t.arange(0,8,4,device=z.device,dtype=t.uint8).view(1,1,2,1))&15).reshape(-1,8,32)
 return (((half(meta[:,:2])*sc)[:,:,None]*qq)-(half(meta[:,2:4])*mn)[:,:,None]).reshape(-1,4096)

def guarded_execution():
    """Disable the traced execution mode that silently diverges on repeated calls."""
    return t.jit.optimized_execution(False)
