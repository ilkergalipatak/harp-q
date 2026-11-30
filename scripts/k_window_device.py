"""Two-slot CPU read window restricted to the compulsory Mistral decoder order."""
from harpq.k_anchor import WIDTH
from harpq.k_window import DenseWindow
from k_host_device import HostResident
from k_lookahead_device import ROLES


class WindowResident(HostResident):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        self.ahead.close()
        self.ahead=DenseWindow(self.reader.load)
        self.order=[f"blk.{i}.{r}.weight" for i in range(32) for r in ROLES]
        if set(self.order)!=set(self.mapping.values()):raise ValueError("not the sealed dense block schedule")

    def linear(self,name,x,arm):
        key=self.mapping[name]
        warm=x.numel()==x.shape[-1] and arm=="full"
        if warm and key==self.order[0]:
            self.ahead.token([(n,len(WIDTH[self.index[n]["kind"]])) for n in self.order
                              if n not in self.host and n not in self.device])
        result=super().linear(name,x,arm)
        if warm and key==self.order[-1]:self.ahead.finish()
        return result
