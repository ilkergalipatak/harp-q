"""Traffic-only screen on demand; all policies keep exactly one device block."""

POLICIES=('zero','lru','bypass')


def host_schedule(period,n):
    if type(period)!=int or period not in range(6) or n<2:raise ValueError('invalid host period')
    return (POLICIES+POLICIES[::-1])[period],[0,1,*(range(n) if period<3 else reversed(range(n)))]


def ttft_pass(comparisons):
    return len(comparisons)==2 and all(len(x['round_ratios'])==2 and max(x['round_ratios'])<=.9
        and x['ratio_ci95'][1]<1 and x['candidate']['p95_ms']<=x['control']['p95_ms'] for x in comparisons)


class HostRecords:
    """Private slots for one immutable manifest. Never return unauthenticated bytes."""
    def __init__(self,policy,slots):
        if policy not in POLICIES or len(slots)!=(0 if policy=='zero' else 3):
            raise ValueError('incorrect host policy or capacity')
        self.policy=policy;self.slots=slots;self.tags={}

    def acquire(self,i,scratch,fetch,verify):
        if type(i)!=int or i not in range(6):raise ValueError('invalid encoder block')
        slot=self.tags.pop(i,None);hit=slot is not None
        if not hit and (self.policy=='lru' or (self.policy=='bypass' and i in (0,2,4))):
            if len(self.tags)==3:slot=self.tags.pop(next(iter(self.tags)))
            else:slot=next(k for k in range(3) if k not in self.tags.values())
        dst=scratch if slot is None else self.slots[slot]
        # Any victim (including a corrupt hit) is untagged before writing or checking.
        size=0 if hit else fetch(i,dst)
        verify(i,dst)
        if slot is not None:self.tags[i]=slot
        return dst,size,-1 if slot is None else slot


def visit_pattern(policy,source_index,frame):
    """Independent closed-form oracle for a cold six-block cyclic scan."""
    if policy not in POLICIES or source_index<0 or frame<=0:raise ValueError('invalid visit')
    return [[i,0 if policy=='bypass' and source_index>0 and i%2==0 else frame,
             i%3 if policy=='lru' else i//2 if policy=='bypass' and i%2==0 else -1] for i in range(6)]


def screen(trace,frame,payload):
    expected=[[i,frame,payload] for i in range(6)]
    if not trace or not 0<payload<=frame or any(row!=expected for row in trace):
        raise ValueError('not one complete ordered ME1 source traversal per row')
    out={'lower_bound':6+3*(len(trace)-1)}
    for policy in ('zero','lru','bypass'):
        slots={};read=hits=peak=0
        for row in trace:
            for i,_,_ in row:
                if i in slots:
                    hits+=1;del slots[i];slots[i]=None
                else:
                    read+=1
                    if policy=='lru' or (policy=='bypass' and i in (0,2,4)):
                        if len(slots)==3:del slots[next(iter(slots))]
                        slots[i]=None
                peak=max(peak,len(slots))
        out[policy]=dict(reads=read,hits=hits,file=read*frame,h2d=(read+hits)*payload,host_bytes=peak*frame)
    out['advance']=(out['bypass']['reads']==out['lower_bound'] and
                    all(100*out['bypass']['file']<=55*out[k]['file'] for k in ('zero','lru')))
    return out
