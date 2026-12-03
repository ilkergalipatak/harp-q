"""Join actual same-stream H2D and expand activities; never infer a copy from clocks."""
BASE, MID, TAIL = 2621440, 1114112, 983040


def check_edges(view, nbytes, first, last):
    if (not isinstance(view,memoryview) or view.itemsize!=1 or view.nbytes!=nbytes or nbytes<64
            or bytes(view[:32])!=first or bytes(view[-32:])!=last):
        raise ValueError('device read-back differs from borrowed source or size')


def align(events, states):
    packets = sorted((s,e,n if k == 'h2d' else 'expand') for s,e,n,k in events
                     if k == 'expand' or (k == 'h2d' and n in (BASE,MID,TAIL)))
    orders = {'fill':(BASE,TAIL,MID), 'stream':(BASE,MID,TAIL),
              'hit':(BASE,MID), 'absent':(BASE,MID)}
    i = stop = 0
    out = []
    for state in states:
        if state not in orders:raise ValueError('unknown terminal state')
        tail = None
        for expected in (*orders[state], 'expand'):
            if i == len(packets):raise ValueError('incomplete device chain')
            s,e,kind = packets[i]
            if not stop<=s<e or kind!=expected:raise ValueError('invalid device packet order')
            if kind==TAIL:tail=(s,e)
            stop=e;i+=1
        out.append((tail,(s,e)))
    if i!=len(packets):raise ValueError('unclaimed device packet')
    return out
