"""Retain the same 55 host FFN payloads as compressed native rows, never both representations."""
from time import perf_counter_ns
from harpq.k_host import eligible
from harpq.k_rows import NativeRows,RowDot
from k_host_device import HostResident


class RowResident(HostResident):
    def __init__(self,*args,host_lib,**kw):
        super().__init__(*args,host_lib=host_lib,**kw)
        self.dot=RowDot(host_lib)

    def reset(self):
        super().reset();self.packed_now=[];self.row_dots=[]

    def planes(self,name,depth):
        result=super().planes(name,depth)
        if eligible(name,self.host,1) and not isinstance(self.host[name],NativeRows):
            m=self.index[name];start=perf_counter_ns()
            self.host[name]=self.dot.pack(m["kind"],self.host[name],*m["shape"])
            self.packed_now.append([name,self.host[name].nbytes,perf_counter_ns()-start])
        return result

    def scheduled_linear(self,name,x,arm):
        key=self.mapping[name]
        if eligible(key,self.host,1) and isinstance(self.host[key],NativeRows):self.row_dots.append(key)
        return super().scheduled_linear(name,x,arm)

    def occupancy(self):
        return [sum(v.nbytes if isinstance(v,NativeRows) else sum(map(len,v)) for v in self.host.values()),
                sum(p.nbytes for vs in self.device.values() for p in vs)]

    def stats(self):
        return dict(super().stats(),admitted_rows=self.packed_now.copy(),row_dots=self.row_dots.copy())
