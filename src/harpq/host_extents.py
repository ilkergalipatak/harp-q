"""Second-tier, request-local cache of authenticated bytes, never direct-buffer aliases."""
try:
    from .thin_step import _verify
except ImportError:
    if __package__:raise
    from thin_step import _verify


class HostExtents:
    def __init__(self,plan):
        self.plan=dict(plan)
        if any(type(n)!=int or n<=0 for n in self.plan.values()):
            raise ValueError("invalid RAM extent")
        self.clear()

    def clear(self):
        self.values={}
        self.bytes=self.hit_bytes=self.hits=0

    def get(self,name,read):
        if name in self.values:
            self.hit_bytes+=self.plan[name]
            self.hits+=1
            return self.values[name]
        data=read(name)  # Must complete authentication before admitting the extent.
        if name not in self.plan:return data
        if memoryview(data).nbytes!=self.plan[name]:raise ValueError("incorrect RAM extent")
        owned=bytes(data)
        self.values[name]=owned
        self.bytes+=len(owned)
        return owned


def validate_host_step(r,j,expected):
    cold=j==0
    if (r.get("packed_cache")!=1073479680 or r.get("entries")!=87
            or r.get("ram_bytes")!=400490496 or r.get("ram_entries")!=29
            or r.get("ram_hits")!=([0,0] if cold else [400490496,29])
            or r.get("projection_h2d")!=([2071461888,160] if cold else [997982208,73])):
        raise ValueError("wrong verified host/GPU residency or projection copy bill")
    _verify(r,j,expected,2071461888 if cold else 597491712,160 if cold else 44)
