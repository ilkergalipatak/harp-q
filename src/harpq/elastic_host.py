"""Per-request admission for authenticated common extents. No change to mandatory reads."""


def admit(mode,charge,n,limit,reserve):
    if (mode not in ('all','none','adaptive') or any(type(x)!=int for x in (charge,n,limit,reserve))
            or charge<0 or n<=0 or not 0<=reserve<limit):
        raise ValueError('invalid admission observation')
    return mode=='all' or (mode=='adaptive' and charge+n+reserve<=limit)


def replay(plan,trace,limit,reserve,mode):
    seen=set();kept={}
    for name,n,charge,keep in trace:
        if (name in seen or plan.get(name)!=n or type(keep)!=bool
                or keep!=admit(mode,charge,n,limit,reserve)):
            raise ValueError('invalid sampled admission trace')
        seen.add(name)
        if keep:kept[name]=n
    if seen!=set(plan):raise ValueError('incomplete request')
    return kept


class ElasticHost:
    def __init__(self,plan,limit,reserve,mode,sample):
        self.plan=dict(plan);self.limit=limit;self.reserve=reserve;self.mode=mode;self.sample=sample
        if any(type(n)!=int or n<=0 for n in self.plan.values()):raise ValueError('invalid extent')
        admit(mode,0,1,limit,reserve)
        self.clear()

    def clear(self):
        self.values={};self.seen=set();self.trace=[]
        self.bytes=self.hits=self.hit_bytes=0

    def get(self,name,read):
        if name in self.values:
            self.hits+=1;self.hit_bytes+=self.plan[name]
            return self.values[name]
        data=read(name)  # O_DIRECT and authentication complete before considering retention.
        if name not in self.plan:return data
        n=self.plan[name]
        if memoryview(data).nbytes!=n:raise ValueError('wrong extent size')
        if name not in self.seen:
            current=self.sample()
            keep=admit(self.mode,current,n,self.limit,self.reserve)
            if keep:
                data=bytes(data);self.values[name]=data;self.bytes+=n
            self.seen.add(name);self.trace.append([name,n,current,keep])
        return data
