"""Replay per-token observations, keeping Linux block I/O distinct from packet counters."""

def base_hits(ranked,gpu_slots,ram_slots,ram_bytes,compact):
    """Predict immutable base hits from descending manifest lengths, independently of C++."""
    gpu=ranked[:gpu_slots]
    candidates=ranked[gpu_slots:]
    if not compact:return gpu,candidates[:ram_slots],0
    used=0;ram=[]
    for packet in candidates:
        span=(packet[0]+63)//64*64
        if span<=ram_bytes-used:
            ram.append(packet)
            used+=span
    return gpu,ram,used


def measured_intervals(events,reads,probe,launch):
    if (probe!=[0,2,0] or len(events)!=4 or len(reads)!=5 or
            any(type(v) is not int or v<0 for v in reads) or reads!=sorted(reads)):
        raise ValueError('missing device cap witness, tokens or monotone I/O')
    stamps=[];ready=None
    for i,event in enumerate(events):
        if len(event)!=5:raise ValueError('malformed token event')
        step,token,begin,rdy,end=event
        if (step!=i or not 0<=token<32000 or begin!=launch or not 0<launch<rdy<end or
                (ready is not None and (ready!=rdy or stamps[-1]>=end))):
            raise ValueError('token order or clock mismatch')
        ready=rdy;stamps.append(end)
    return dict(tokens=[e[1] for e in events],setup_ns=ready-launch,prefill_ns=stamps[0]-ready,
                launch_to_token_ns=stamps[0]-launch,decode_ns=[b-a for a,b in zip(stamps,stamps[1:])],
                read_bytes_at_ready=reads[0],prefill_read_bytes=reads[1]-reads[0],
                decode_read_bytes=[b-a for a,b in zip(reads[1:],reads[2:])])
