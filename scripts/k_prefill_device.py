"""Double-buffer only the compulsory disk misses of the current first dense forward."""
from harpq.k_anchor import WIDTH
from harpq.k_window import DenseWindow
from k_host_device import HostResident
from k_lookahead_device import ROLES
from k_window_device import WindowResident


class ColdWindowMixin:
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.cold_worker=DenseWindow(self.reader.load)
        self.cold_order=tuple(f"blk.{i}.{r}.weight" for i in range(32) for r in ROLES)
        if set(self.cold_order)!=set(self.mapping.values()):raise ValueError("unknown dense graph")
        self.cold_issued=False;self.cold_jobs=[]

    def disk_parts(self,name,depth):
        if self.cold_worker.active:
            result=self.cold_worker.take(name,depth)
            self.cold_jobs.append(name)
            return result
        return super().disk_parts(name,depth)

    def linear(self,name,x,arm):
        key=self.mapping[name]
        if not self.cold_issued and key==self.cold_order[0] and arm=="full" and x.numel()>x.shape[-1]:
            plan=[(n,len(WIDTH[self.index[n]["kind"]])) for n in self.cold_order if n not in self.host and n not in self.device]
            self.cold_worker.token(plan);self.cold_worker.begin(plan);self.cold_issued=True
        result=super().linear(name,x,arm)
        if key==self.cold_order[-1] and self.cold_worker.active:
            self.cold_worker.end();self.cold_worker.finish()
        return result


class PrefillThenWindow(ColdWindowMixin,WindowResident):pass
class PrefillThenHost(ColdWindowMixin,HostResident):pass
