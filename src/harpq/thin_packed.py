"""Deterministic first-use storage for already authenticated compressed tensors."""


def placement(order,sizes,cap):
    if type(cap)!=int or cap<0:
        raise ValueError("invalid packed byte budget")
    chosen={}
    seen=set()
    for n in order:
        size=sizes.get(n,0)
        if n in seen or type(size)!=int or size<=0:
            raise ValueError("invalid projection inventory")
        seen.add(n)
        if size<=cap:
            chosen[n]=size
            cap-=size
    return chosen


class DemandCache:
    def __init__(self,plan):
        self.plan=dict(plan)
        self.values={}
        self.bytes=0

    def get(self,name,fetch):
        if name in self.values:
            return self.values[name]
        v=fetch(name)
        if name in self.plan:
            size=v.nbytes if hasattr(v,"nbytes") else len(v)
            if size!=self.plan[name]:
                raise ValueError("packed admission extent differs from registered size")
            self.values[name]=v
            self.bytes+=size
        return v
