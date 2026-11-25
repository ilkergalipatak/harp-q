"""CPU replay of one successful, complete projection's exclusive diagnostic clocks."""
from collections import Counter
from statistics import median
PHASES=('other','workspace','stage_seed','policy_ownership','ssd_source_setup','ssd_submit_wait',
        'host_validation','ram_copy','transfer_enqueue','compute_wait_finite','finalization')


def decode_phases(raw,ledger,prefix):
    n=len(PHASES)
    if len(raw)!=1+2*n or any(type(v) is not int or v<0 for v in raw):
        raise ValueError('invalid clock fields')
    total=raw[0];ns=dict(zip(PHASES,raw[1:n+1],strict=True))
    counts=dict(zip(PHASES,raw[n+1:],strict=True))
    requests=ledger['requests'];gpu=ledger['gpu_hits'];ram=ledger['ram_hits']
    ssd=requests-gpu-ram
    expected=dict(workspace=1,stage_seed=prefix,ssd_source_setup=ssd,ssd_submit_wait=ssd,
                  host_validation=requests-gpu,transfer_enqueue=requests-gpu,
                  compute_wait_finite=ledger['chunks'],finalization=1)
    if (min(gpu,ram,ssd)<0 or ledger['chunks']!=requests or not 1<=prefix<=4 or
            total<=0 or sum(ns.values())!=total or any(ns[k] and not counts[k] for k in PHASES) or
            any(counts[k]!=v for k,v in expected.items()) or not ram<=counts['ram_copy']<=ram+ssd):
        raise ValueError('phase-clock and packet ledger mismatch')
    return dict(native_ns=total,ns=ns,counts=counts)


def extent_partition(rows,expected_groups,wall_ns):
    """Replace the *inclusive* SSD wait bucket with three disjoint host intervals."""
    parts=Counter()
    groups=0
    for row in rows:
        ns=row['ns']; ext=row['extent']
        g,read,crc=(ext[k] for k in ('groups','direct_readv_ns','crc_account_ns'))
        if (any(type(v) is not int or v<0 for v in (g,read,crc)) or
                2*g>row['counts']['ssd_submit_wait'] or (not g and (read or crc)) or
                read+crc>ns['ssd_submit_wait'] or sum(ns.values())!=row['native_ns']):
            raise ValueError('extent clocks inconsistent with parent projection')
        groups+=g
        parts.update({k:v for k,v in ns.items() if k!='ssd_submit_wait'})
        parts.update(direct_readv=read,crc_account=crc,ssd_wait_other=ns['ssd_submit_wait']-read-crc)
    if not rows or groups!=expected_groups or wall_ns<sum(parts.values()):
        raise ValueError('extent counts or wall envelope inconsistent')
    parts['outside_native']=wall_ns-sum(parts.values())
    return dict(parts)


def activity_stats(events,ledger,projections):
    """Union is busy time for *recorded* copies, kernels and memsets, not device utilization."""
    sums=Counter();counts=Counter();volume=Counter()
    busy=0;first=end=None
    for lo,hi,kind,size in sorted(events):
        if hi<=lo or lo<0 or size<0 or kind not in ('h2d','d2h','d2d','gemv','finite','other_kernel','memset'):
            raise ValueError('bad device activity')
        if kind=='d2h' and size!=4:raise ValueError('non-status transfer in forward range')
        if first is None:first=end=lo
        busy+=max(0,hi-max(lo,end));end=max(end,hi)
        sums[kind]+=hi-lo;counts[kind]+=1;volume[kind]+=size
    if (first is None or volume['h2d']!=ledger['weight_h2d'] or
            counts['h2d']!=ledger['requests']-ledger['gpu_hits'] or volume['d2h']!=ledger['status_d2h'] or
            counts['gemv']!=ledger['chunks'] or counts['finite']!=ledger['chunks']+projections):
        raise ValueError('incomplete CUDA capture or traffic not explained by native ledger')
    return dict(sum_ns=dict(sums),counts=dict(counts),bytes=dict(volume),union_ns=busy,range_ns=end-first)


def auth_clock_step(rows,order,ledger,prefix,groups,wall_ns):
    """Check the per-matrix host counters against the forward's independent traffic ledger."""
    if [r['matrix'] for r in rows]!=order or len(set(order))!=len(order):
        raise ValueError('missing or reordered projection clocks')
    total=Counter()
    for r in rows:
        c=r['counts'];ns=r['ns']
        if set(c)!=set(ns) or set(c)!=set(PHASES):raise ValueError('wrong phase names')
        requests=c['compute_wait_finite']
        gpu=requests-c['host_validation']
        ram=requests-gpu-c['ssd_submit_wait']
        packet=dict(requests=requests,chunks=requests,gpu_hits=gpu,ram_hits=ram)
        decode_phases([r['native_ns'],*[ns[k] for k in PHASES],*[c[k] for k in PHASES]],packet,prefix)
        total.update(packet)
    if any(total[k]!=ledger[k] for k in ('requests','chunks','gpu_hits','ram_hits')):
        raise ValueError('phase counters disagree with packet ledger')
    return dict(groups=groups,parts_ns=extent_partition(rows,groups,wall_ns))


def worker_saving(serial,helper):
    if len(serial)!=3 or len(helper)!=3 or any(type(x) is not int or x<=0 for x in [*serial,*helper]):
        raise ValueError('expected three measured positive decode intervals in both arms')
    return (1-median(helper)/median(serial))*100


def auth_peaks_match(prior,current):
    # Pinned x86-64 experiment: one owner pointer and one uint64 dispatch counter in sizeof(Impl).
    return current==dict(prior,bookkeeping=prior['bookkeeping']+16)
