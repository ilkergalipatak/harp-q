"""Replay per-token observations, keeping Linux block I/O distinct from packet counters."""

def dense_cache_floor(payload,gpu,ram,logical,aligned,h2d):
    """One pass over distinct, unchanged packets. Only designated caches retain bytes.

    Even an ideal, zero-padding, byte-granular cache cannot retain more than its
    capacity at pass start. The slack is a ceiling on byte savings, not on latency.
    """
    if any(type(v) is not int or v<0 for v in (payload,gpu,ram,logical,aligned,h2d)) or not payload:
        raise ValueError('expected byte counts for a nonempty pass')
    ssd_floor=max(0,payload-gpu-ram)
    h2d_floor=max(0,payload-gpu)
    if not (ssd_floor<=logical<=h2d<=payload and aligned>=logical and h2d>=h2d_floor and h2d-logical<=ram):
        raise ValueError('impossible traffic for a single dense pass')
    return dict(logical_floor=ssd_floor,h2d_floor=h2d_floor,logical_headroom=logical-ssd_floor,
                aligned_headroom=aligned-ssd_floor,h2d_headroom=h2d-h2d_floor)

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


def sustained_stop(tokens):
    if (not 1<=len(tokens)<=32 or any(type(v) is not int or not 0<=v<32000 for v in tokens)
            or 2 in tokens[:-1] or (len(tokens)<32 and tokens[-1]!=2)):
        raise ValueError('incomplete or invalid sustained greedy continuation')
    return 'eos' if tokens[-1]==2 else 'limit'


def replay_sequence(prompt,tokens):
    sustained_stop(tokens)
    if len(prompt)!=16 or any(type(v) is not int or not 0<=v<32000 for v in prompt):
        raise ValueError('expected a complete 16-ID prompt')
    return list(prompt)+list(tokens[:-1])


def check_sustained_logits(native,dense,prompt,tokens):
    import numpy as np
    shape=(len(replay_sequence(prompt,tokens)),32000)
    if any(a.shape!=shape or a.dtype!=np.float32 or not np.isfinite(a).all() for a in (native,dense)):
        raise ValueError('bad complete logit trajectory')
    a=native.argmax(-1);b=dense.argmax(-1)
    if (not np.allclose(native,dense,atol=.002,rtol=.002) or a[15:].tolist()!=tokens
            or b[15:].tolist()!=tokens):
        raise ValueError('dense replay does not reproduce generated continuation')
    return dict(max_abs=float(np.abs(native-dense).max()),positions=shape[0],
                all_position_argmax_matches=int((a==b).sum()),greedy_matches=len(tokens))


def measured_intervals(events,reads,probe,launch,*,sustained=False):
    if sustained:
        if any(len(e)!=5 for e in events):raise ValueError('malformed sustained event')
        sustained_stop([e[1] for e in events])
    if (probe!=[0,2,0] or (not sustained and len(events)!=4) or len(reads)!=len(events)+1 or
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
