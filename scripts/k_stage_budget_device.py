"""Spend only slack from the old two transfer slots; never fetch a promoted weight in advance."""
import torch
from harpq.k_anchor import WIDTH
from harpq.k_resident import cost
from harpq.k_stage_budget import stage_plan
from k_cache_device import Resident
from k_host_device import HostResident


class StageBudgetResident(HostResident):
    def configure_stage(self,mode):
        if mode not in ("size","keep") or self.host or self.device or self.ring:raise ValueError("late stage plan")
        self.old_capacity=self.capacity
        self.capacity,names=stage_plan({n:cost(n,m)[1] for n,m in self.reader.index.items()},self.slots,self.capacity)
        self.keep=set(names) if mode=="keep" else set()

    def reset(self):
        super().reset();self.moves=[];self.failed_moves=[]

    def planes(self,name,depth):
        if (self.in_block is not None and name in self.keep and name in self.host
                and depth==len(WIDTH[self.index[name]["kind"]])==len(self.host[name])):
            parts=self.host[name];widths=WIDTH[self.index[name]["kind"]]
            try:
                resident=[self.device_plane(self.host_plane(p),w) for p,w in zip(parts,widths,strict=True)]
            except torch.OutOfMemoryError:
                self.failed_moves.append(name)  # old RAM copy still intact; fall back to the small staging ring
            else:
                size=sum(t.nbytes for t in resident)
                if size!=sum(map(len,parts)):raise ValueError("changed payload during promotion")
                self.device[name]=resident;del self.host[name]
                self.moves.append([name,size]);self.sources.append("ram");self.traffic.append([name,depth,0,size])
                return resident
        # A call outside the eligible warm host-dot graph must not overflow a smaller transport slot.
        if self.in_block is not None and name in self.host and cost(name,self.index[name])[1]>self.capacity:
            return Resident.planes(self,name,depth)
        return super().planes(name,depth)

    def stats(self):
        return dict(super().stats(),moved=self.moves.copy(),fallback=self.failed_moves.copy(),
                    old_capacity=self.old_capacity,reachable_capacity=self.capacity)
