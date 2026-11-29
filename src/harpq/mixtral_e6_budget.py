"""Fixed, panel-blind budget rule for the two-block E6 experiment (256-KiB slots)."""
SLOT = 256 * 1024


def visits(rows, prefill=6):
    if not 1 <= prefill <= len(rows) or any(len(r)!=2 or len(set(r))!=2 or
            any(type(i)!=int or not 0<=i<8 for i in r) for r in rows):
        raise ValueError('invalid routing panel')
    counts=[int(any(i in r for r in rows[:prefill])) for i in range(8)]
    for row in rows[prefill:]:
        for e in row: counts[e]+=1
    return counts


def donor(counts):
    if len(counts)!=8 or any(type(n)!=int or n<0 for n in counts):
        raise ValueError('invalid visits')
    return min((i for i in range(8) if i!=6), key=lambda i:(counts[i],i))


def placement(source, swap):
    if type(source)!=int or source not in (0,1,2,3,4,5,7):
        raise ValueError('invalid E6 donor')
    slots={**{f'att{i}':256 for i in (0,1)}, **{f'e{i}':576 for i in range(8)}}
    if swap:
        # Peak prefill precision: 32*2 Q + 8*2 K + 8*3 V + 32*3 O = 200.
        slots.update(att0=200,att1=200,e6=864)
        slots[f'e{source}']-=176
    return slots


def memory_delta(new, control):
    """Keep the explicit allocation envelope separate from sampled device-wide use."""
    delta={k:new[k]-control[k] for k in ('pool','streaming','workspace',
           'torch_peak_reserved','torch_peak_allocated','cuda_peak_sampled')}
    delta['native_plus_torch_reserved_bound']=sum(delta[k] for k in
            ('pool','streaming','workspace','torch_peak_reserved'))
    delta['no_increase_at_samples']=delta['cuda_peak_sampled']<=0
    return delta
