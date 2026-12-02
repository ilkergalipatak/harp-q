"""Install only on a diagnostic worker, after prefill. No clock on the speed arms."""
import cProfile
from time import monotonic_ns as now
from harpq.funded_cost import FIELDS, partition


class Probe:
    def __init__(self,e):
        self.reset()
        def wrap(owner,attr,key,fence=False,reader=False):
            fn=getattr(owner,attr)
            def measured(*args,**kw):
                if fence:e.stream.synchronize()
                start=now()
                if reader:
                    prof=cProfile.Profile()
                    result=prof.runcall(fn,*args,**kw)
                    for rec in prof.getstats():
                        if not isinstance(rec.code,str):continue
                        if 'readinto' in rec.code:k='parent_read'
                        elif 'openssl_sha256' in rec.code:k='parent_sha'
                        else:continue
                        self.ns[k]+=round(1e9*rec.inlinetime);self.calls[k]+=rec.callcount
                else:result=fn(*args,**kw)
                if fence:e.stream.synchronize()
                self.ns[key]+=now()-start;self.calls[key]+=1
                return result
            setattr(owner,attr,measured)
        wrap(e,'acquire','parent');wrap(e.reader,'load','parent_load',reader=True)
        wrap(e,'upload','parent_h2d',True);wrap(e,'direct','child_read')
        wrap(e,'put_joint','child_check');wrap(e,'send_children','child_h2d',True)
        for k in ('op','b1','dot'):wrap(e,k,'project',True)

    def reset(self):
        self.calls=dict.fromkeys(FIELDS,0);self.ns=dict.fromkeys(FIELDS,0)

    def receipt(self,wall):
        return dict(ns=partition(wall,self.ns),calls=dict(self.calls))
