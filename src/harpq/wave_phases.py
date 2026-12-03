"""Classify a timed decode only when its counters reconcile to the observed extents."""
def observed_bill(gates, coupled, terminal):
    for (paid,calls),unit in ((coupled,3735552),(terminal,983040)):
        if type(paid)!=int or type(calls)!=int or calls<0 or paid!=unit*calls:
            raise ValueError('inconsistent physical packet extent')
    if tuple(gates)!=(coupled[0]+terminal[0],coupled[1]+terminal[1]):
        raise ValueError('timed gate counts differ from physical witness')
    return terminal[1],terminal[0]
