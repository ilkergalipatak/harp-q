"""Uniform progressive precision selected per full forward, never from future token IDs."""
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
        return bool(self.steps and not self.steps[-1]['fallback_projections'] and
                    self.steps[-1]['quotes']==list(session.aligned_read_quotes()))

    def run(self,session,state,phase,members,columns,forward):
        costs=session.aligned_read_quotes()
        prefix=next((p for p in self.prefixes if p<=len(costs) and costs[p-1]<=self.limit),None)
        if prefix is None:
            raise ValueError(f"no eligible complete prefix fits {self.limit} aligned weight bytes; quotes={costs}")
        quote=costs[prefix-1]
        previous=state.prefix
        session.begin_read_limit(quote)
        try:
            state.prefix=prefix
            result=forward()
        finally:
            state.prefix=previous
            charged=session.end_read_limit()
        completed=state.counts['ssd_physical']
        fallback=state.counts.get('fallback_projections',0)
        if not 0<=completed<=charged<=quote or (not fallback and completed!=quote):
            raise RuntimeError("native weight-read ledger differs from forward quote")
        self.steps.append(dict(phase=phase,members=list(members),columns=columns,quotes=list(costs),
                               prefix=prefix,charged=charged,completed=completed,fallback_projections=fallback))
        return result
