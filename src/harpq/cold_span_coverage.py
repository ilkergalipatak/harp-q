"""A partition of observed cold-read wall time, not a latency counterfactual."""


def breakdown(service,checks,device):
    events=[]
    for k,spans in enumerate((service,checks,device)):
        for a,b in spans:
            if not 0<=a<b:raise ValueError('invalid trace interval')
            events.extend(((a,k,1),(b,k,-1)))
    live=[0]*3;parts=[0]*4;last=0
    for t,k,d in sorted(events):
        if t>last and live[0]:
            if live[0]!=1:raise ValueError('shared scratch jobs overlapped')
            parts[bool(live[1])+2*bool(live[2])]+=t-last
        live[k]+=d;last=t
    return dict(service=sum(parts),checks_only=parts[1],device_only=parts[2],both=parts[3],neither=parts[0])
