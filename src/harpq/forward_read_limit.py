"""Uniform progressive precision selected per full forward, never from future token IDs."""
from contextlib import nullcontext


class ForwardReadLimit:
    def __init__(self,limit,prefixes):
        if type(limit) is not int or not 0<=limit<1<<64:
            raise ValueError("expected an unsigned 64-bit aligned-weight-read limit in bytes")
        if (not prefixes or any(type(p) is not int or not 1<=p<=4 for p in prefixes)
                or len(set(prefixes))!=len(prefixes)):
            raise ValueError("provide a nonempty, explicit set of allowed precision prefixes (1..4)")
        self.limit=limit
        self.prefixes=tuple(sorted(prefixes,reverse=True))
        self.steps=[]

    def stable_for_draft(self,session):
        """Never assume a cold first-pass admission holds for all speculative positions."""
        return bool(self.steps and 'row_io' not in self.steps[-1] and not self.steps[-1]['fallback_projections'] and
                    self.steps[-1]['quotes']==list(session.aligned_read_quotes()))

    def run(self,session,state,phase,members,columns,forward,*,row_request=None):
        costs=session.aligned_read_quotes()
        rows=0 if row_request is None else row_request.quote
        if type(rows) is not int or rows<0 or rows%4096:raise ValueError('invalid aligned row quote')
        combined=[v+rows for v in costs]
        prefix=next((p for p in self.prefixes if p<=len(costs) and combined[p-1]<=self.limit),None)
        if prefix is None:
            raise ValueError(f"no eligible complete prefix fits {self.limit} aligned weight bytes; quotes={combined}")
        quote=costs[prefix-1]
        previous=state.prefix
        session.begin_read_limit(quote)
        try:
            state.prefix=prefix
            with (row_request if row_request is not None else nullcontext()):
                result=forward()
        finally:
            state.prefix=previous
            charged=session.end_read_limit()
        completed=state.counts['ssd_physical']
        fallback=state.counts.get('fallback_projections',0)
        if not 0<=completed<=charged<=quote or (not fallback and completed!=quote):
            raise RuntimeError("native weight-read ledger differs from forward quote")
        extra={}
        if row_request is not None:
            if row_request.charged!=rows or not 0<row_request.returned<=rows:
                raise RuntimeError('direct row ledger differs from reservation')
            extra=dict(combined_quotes=combined,combined_charged=charged+rows,
                       row_io=dict(quoted=rows,charged=rows,returned=row_request.returned))
        self.steps.append(dict(phase=phase,members=list(members),columns=columns,quotes=list(costs),**extra,
                               prefix=prefix,charged=charged,completed=completed,fallback_projections=fallback))
        return result
