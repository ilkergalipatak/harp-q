"""Lazy immutable W6 prefix slots. No standalone suffix or hydrated weight cache."""
from .granite_rtn_wire import Reader,length


class PrefixSlots:
    def __init__(self,reader,tiers,upload,clone_device,join_device):
        if not isinstance(reader,Reader) or any(n not in reader.index or t not in ("ram","gpu") for n,t in tiers.items()):
            raise ValueError("invalid fixed placement")
        self.reader,self.tiers,self.upload,self.clone,self.join=reader,dict(tiers),upload,clone_device,join_device
        self.clear()

    def clear(self):
        self._entries={};self._sizes={"gpu":0,"ram":0}

    def sizes(self):
        return self._sizes["gpu"],self._sizes["ram"]

    def storage_sizes(self):
        """Query backing allocations outside timing; a view may hide a larger buffer."""
        totals={"gpu":0,"ram":0}
        for tier,obj,_ in self._entries.values():
            if tier=="gpu":totals[tier]+=obj.untyped_storage().nbytes()
            else:
                if obj.base is not None:raise ValueError("RAM prefix does not own storage")
                totals[tier]+=obj.nbytes
        return totals["gpu"],totals["ram"]

    def get(self,name,depth,host):
        if depth not in (3,4):raise ValueError("expected selected W6 or W8")
        r=self.reader;m=r.index[name];rows,cols=m["shape"]
        base=rows//128*sum(length(cols,i) for i in range(3))
        entry=self._entries.get(name)
        if entry is None:
            actual,file,n=r.load(name,depth,host);raw=self.upload(host[:n])
            tier=self.tiers.get(name)
            if tier and actual>=3:
                # A W6 slice of a W8 backing allocation would exceed the cap.
                payload=host[:base].copy() if tier=="ram" else raw if n==base else self.clone(raw[:base])
                parents=tuple(r.receipts[(name,2,m["sha"][2])])
                self._entries[name]=(tier,payload,parents);self._sizes[tier]+=base
            return raw,(actual,"disk",file,n)
        tier,payload,parents=entry
        actual,file,extra=3,0,0
        if depth==4:
            actual,file,extra=r._read_range(name,3,4,host[base:],parents)
        if tier=="ram":
            host[:base]=payload;raw=self.upload(host[:base+extra]);h2d=base+extra
        else:
            raw=self.join((payload,self.upload(host[base:base+extra]))) if extra else payload
            h2d=extra
        return raw,(actual,tier,file,h2d)
