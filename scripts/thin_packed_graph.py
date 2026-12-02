"""Keep both vocabulary matrices compressed; use gate scratch for output tiles."""
import torch as t
from torch.nn.functional import linear
from thin_k_expand import emit
try:
    from harpq.thin_packed import DemandCache,placement
except ModuleNotFoundError as exc:
    if exc.name!="harpq.thin_packed":raise
    from thin_packed import DemandCache,placement


def expand(p,w,six,rotary=False):
    n=w.numel()
    assert w.is_contiguous() and n%1024==0
    emit[(n//1024,)](p,w,w.shape[-1],six,rotary,1024,enable_fp_fusion=False)
    return w


class Vocab(t.nn.Module):
    def __init__(self,b,name,w):
        super().__init__()
        wire,shape,heads=b.spec[name]
        assert tuple(shape)==(32000,4096) and not heads
        self.six=b.rows[wire][3]=="Q6_K"
        self.p=t.frombuffer(b.read(name),dtype=t.uint8).cuda().reshape(32000,-1)
        self.w=w
        self.embedding=name=="model.embed_tokens.weight"

    def forward(self,x):
        if self.embedding:
            selected=self.p.index_select(0,x.reshape(-1))
            dest=t.empty((x.numel(),4096),dtype=t.float32,device=x.device)
            return expand(selected,dest,self.six).view(*x.shape,4096)
        parts=[]
        for p in self.p.split(8000):
            w=self.w.view(-1)[:8000*4096].view(8000,4096)
            parts.append(linear(x,expand(p,w,self.six)))
        return t.cat(parts,dim=-1)


class Projections:
    def __init__(self,b,e,names):
        self.b,self.e=b,e
        sizes={n:b.extents[b.spec[n][0]][1] for n in names}
        self.plan=placement(names,sizes,1024<<20)
        if len(self.plan)!=87 or sum(self.plan.values())!=1073479680:
            raise ValueError("unregistered first-use selection")
        self.all=set(names);self.names=[]
        self.cache=DemandCache(self.plan)

    @property
    def paid(self):return self.b.paid
    @property
    def calls(self):return self.b.calls
    def __contains__(self,n):return n in self.all
    def _upload(self,n):
        return t.frombuffer(self.b.read(n),dtype=t.uint8).cuda()
    def __getitem__(self,n):
        self.names.append(n)
        if self.e.pending is not None:raise RuntimeError("gate/up pair in use")
        wire,(rows,cols),heads=self.b.spec[n]
        p=self.cache.get(n,self._upload)
        dest=self.e.w[0].view(-1)[:rows*cols].view(rows,cols)
        return expand(p,dest,self.b.rows[wire][3]=="Q6_K",bool(heads))

    def clear(self):
        self.cache=DemandCache(self.plan)
        t.cuda.synchronize()
        t.cuda.empty_cache()

    def receipt(self):
        return dict(packed_cache=self.cache.bytes,entries=len(self.cache.values))


class HostProjections(Projections):
    """Fill disjoint host slots on first use; host hits still copy their packed bytes."""
    def __init__(self,b,e,names):
        super().__init__(b,e,names)
        try:from harpq.host_extents import HostExtents
        except ModuleNotFoundError as exc:
            if exc.name!="harpq.host_extents":raise
            from host_extents import HostExtents
        sizes={n:b.extents[b.spec[n][0]][1] for n in names}
        host=placement([n for n in names if n not in self.plan],sizes,384<<20)
        if len(host)!=29 or sum(host.values())!=400490496:
            raise ValueError("unregistered second-tier layout")
        self.ram=HostExtents(host)
        self.sent=self.copies=0
        self.previous=(0,0,0,0)

    def _upload(self,n):
        # A read-only CPU alias is used only as the source of a synchronous H2D copy.
        device=t.frombuffer(self.ram.get(n,self.b.read),dtype=t.uint8).cuda()
        self.sent+=device.nbytes;self.copies+=1
        return device

    def receipt(self):
        current=(self.ram.hit_bytes,self.ram.hits,self.sent,self.copies)
        delta=[a-b for a,b in zip(current,self.previous,strict=True)]
        self.previous=current
        return dict(super().receipt(),ram_bytes=self.ram.bytes,ram_entries=len(self.ram.values),
                    ram_hits=delta[:2],projection_h2d=delta[2:])

    def clear(self):
        super().clear()
        self.ram.clear()
        self.sent=self.copies=0;self.previous=(0,0,0,0)
