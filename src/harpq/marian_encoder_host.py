"""Traffic-only screen on demand; all policies keep exactly one device block."""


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
