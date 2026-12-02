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
        for key,a,b in self.events:ms[key].append(a.elapsed_time(b))
        self.events.clear();row['cuda_ms']=ms
        return row
