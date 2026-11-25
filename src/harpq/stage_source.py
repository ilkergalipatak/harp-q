"""Independent direct-source predictions for the compact Mistral W6 study."""


def opening_count(inventory,warm,mode):
    if mode not in ('stage','packet'):raise ValueError('unknown source lifetime')
    packets,gpu,ram=inventory
    count=0
    for matrix,n in packets.items():
        bases=n//3
        hits=(gpu.get(matrix,0)+ram.get(matrix,0)) if warm else 0
        if bases<1 or n%3 or not 0<=hits<=bases:raise ValueError('invalid W6 packet inventory')
        count+=n-hits if mode=='packet' else 2+int(bases>hits)
    return count


def matched_decode(packet,stage):
    for arm in (packet,stage):
        if len(arm)!=3 or any(type(t) is not int or t<=0 for t in arm):
            raise ValueError('expected three positive decode intervals per run')
    p,s=sorted(packet)[1],sorted(stage)[1]
    return dict(packet_ns=p,stage_ns=s,reduction_fraction=(p-s)/p,passed=100*s<=95*p)
