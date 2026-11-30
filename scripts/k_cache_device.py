"""Single-request lazy, compressed two-tier residency for a manifest-bound K Engine."""
import numpy as np
import torch
from k_anchor_device import Engine
from harpq.k_anchor import WIDTH
from harpq.k_resident import StageReader,allocate,cost


class Resident(Engine):
    def __init__(self,root,index,mapping,checksum,*,ram,gpu,extra,tail_ram=0,reader_type=StageReader):
        super().__init__(root,index,mapping,checksum)
        projs={n:m for n,m in index.items() if n.startswith('blk.')}
        self.reader=reader_type(root,projs,checksum=checksum)
        self.slots=allocate({n:cost(n,m) for n,m in projs.items()},ram,gpu,extra,tail_ram=tail_ram)
        self.host={};self.device={}

    def reset(self):
        super().reset();self.sources=[]

    @staticmethod
    def host_plane(b):
        return torch.from_numpy(np.frombuffer(b,'u1').copy())

    @staticmethod
    def device_plane(t,w):
        return t.cuda().reshape(-1,w)

    def disk_parts(self,name,depth):
        return self.reader.load(name,depth)

    def planes(self,name,depth):
        if not name.startswith('blk.'):return super().planes(name,depth)
        widths=WIDTH[self.index[name]['kind']]
        if type(depth)!=int or not 1<=depth<=len(widths):raise ValueError('bad prefix')
        read=copy=0
        if name in self.device:source='gpu';planes=self.device[name][:depth]
        else:
            if name in self.host:source='ram';parts=self.host[name][:depth]
            else:source='disk';parts,read=self.disk_parts(name,depth)
            planes=[self.device_plane(self.host_plane(b),w) for b,w in zip(parts,widths)]
            copy=sum(p.nbytes for p in planes)
            if copy!=sum(map(len,parts)):raise ValueError('incorrect H2D')
            if source=='disk' and len(parts)==len(widths):
                if self.slots.get(name)=='ram':self.host[name]=parts
                if self.slots.get(name)=='gpu':self.device[name]=planes
        self.traffic.append([name,len(planes),read,copy]);self.sources.append(source)
        return planes

    def occupancy(self):
        return [sum(len(b) for vs in self.host.values() for b in vs),
                sum(p.nbytes for vs in self.device.values() for p in vs)]
