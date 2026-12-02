"""Install only after the entire cold prefix; one caller thread and one CUDA stream."""
from functools import partial
import os
import torch
from harpq.v4_wall import Wall
from replay_channel_bands import direct


class Profile:
    def __init__(self,e,host):
        w=self.wall=Wall();self.events=[]
        if e.ring is None:
            read=partial(direct,preadv=w.wrap('optional_preadv',os.preadv))
            e.store.read_extent=w.wrap('optional_io_other',read)
        else:
            e.ring.op=w.wrap('queue_submit_wait',e.ring.op)
            e.ring.prepare=w.wrap('queue_prepare',e.ring.prepare)
        for obj,attr,key in ((e.store,'fetch','verify_cache'),(e,'pack_role','pack'),
                             (e,'copy_role','child_upload'),(e,'acquire','parent_prepare'),
                             (e,'upload','parent_upload'),(host,'op','host_gate')):
            setattr(obj,attr,w.wrap(key,getattr(obj,attr)))
        for obj,key in ((e,'ffn'),(e.op,'attention')):
            setattr(obj,'call',self.device(key,obj.call,e.stream))

    def device(self,key,fn,stream):
        def timed(*args):
            a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
            a.record(stream);rc=fn(*args);b.record(stream);self.events.append((key,a,b))
            return rc
        return timed

    def finish(self,total):
        row=self.wall.finish(total);ms={'ffn':[],'attention':[]}
        # The live driver has already synchronized and stopped its clock.
        for key,a,b in self.events:ms.setdefault(key,[]).append(a.elapsed_time(b))
        self.events.clear();row['cuda_ms']=ms
        return row


class ServiceProfile(Profile):
    """No added synchronization; enable only after cold fill on the optimized path."""
    def __init__(self,e,host):
        if e.dma_mode!='overlap' or e.auth is None or e.auth.workers!=4 or len(host.names)!=32:
            raise ValueError('requires overlapped, native-four, fully RAM-resident gates')
        super().__init__(e,host)
        w=self.wall
        original=e.linear
        gate=w.wrap('gate_boundary',original)
        def dispatch(n,x,plan):
            return (gate if n in host.names else original)(n,x,plan)
        e.linear=dispatch
        for obj,name,key in ((e,'rank','live_rank'),(e.auth,'fn','native_hash'),
                             (e.auth,'pack','auth_pack'),(e,'release_host','parent_fence')):
            setattr(obj,name,w.wrap(key,getattr(obj,name)))
        # These intervals may include stream idle time between host calls.
        # They are not pure hardware DMA durations and are never added to wall time.
        for attr,key in (('upload','parent_upload'),('copy_role','child_upload')):
            setattr(e,attr,self.device(key,getattr(e,attr),e.stream))
