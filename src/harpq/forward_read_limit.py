"""Select progressive precision before reading any weights for the current forward."""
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
        return bool(self.steps and 'row_io' not in self.steps[-1] and 'head_io' not in self.steps[-1] and not self.steps[-1]['fallback_projections'] and
                    self.steps[-1]['quotes']==list(session.aligned_read_quotes()))

    def _admit(self,costs,combined,state):
        prefix=next((p for p in self.prefixes if p<=len(costs) and combined[p-1]<=self.limit),None)
        if prefix is None:
            raise ValueError(f"no eligible complete prefix fits {self.limit} aligned weight bytes; quotes={combined}")
        return costs[prefix-1],dict(prefix=prefix),nullcontext()

    def run(self,session,state,phase,members,columns,forward,*,row_request=None,head_request=None):
        costs=session.aligned_read_quotes()
        rows=0 if row_request is None else row_request.quote
        if type(rows) is not int or rows<0 or rows%4096:raise ValueError('invalid aligned row quote')
        head=0 if head_request is None else head_request.quote
        if head_request is not None and (type(head) is not int or head<=0 or head%4096):
            raise ValueError('invalid aligned head quote')
        combined=[v+rows+head for v in costs]
        quote,decision,schedule=self._admit(costs,combined,state)
        previous=state.prefix
        session.begin_read_limit(quote)
        try:
            state.prefix=decision['prefix'] or 2
            with schedule,(row_request if row_request is not None else nullcontext()),(head_request or nullcontext()):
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
            extra['row_io']=dict(quoted=rows,charged=rows,returned=row_request.returned)
        if head_request is not None:
            if not head_request.finished or head_request.charged!=head or head_request.returned!=head:
                raise RuntimeError('direct output ledger differs from reservation')
            extra['head_io']=dict(quoted=head,charged=head,returned=head,verified_slabs=head_request.verified)
        if extra:extra.update(combined_quotes=combined,combined_charged=charged+rows+head)
        self.steps.append(dict(phase=phase,members=list(members),columns=columns,quotes=list(costs),**extra,
                               **decision,charged=charged,completed=completed,fallback_projections=fallback))
        return result


class LayerReadLimit(ForwardReadLimit):
    """Optional repaired Mistral W4/W6 policy; retain only base packets across forwards."""
    # Bit-reversal gives nested, evenly spread sets without using text or future logits.
    order=tuple(int(f'{i:05b}'[::-1],2) for i in range(32))

    def __init__(self,limit,layers,stage_bytes):
        super().__init__(limit,(2,3))
        if len(layers)!=32 or type(stage_bytes) is not int or stage_bytes<=0 or stage_bytes%4096:
            raise ValueError('invalid 32-layer stage cost')
        self.layers=layers
        self.stage_bytes=stage_bytes

    def stable_for_draft(self,session):
        return False

    def _admit(self,costs,combined,state):
        from .mistral_mixed import block_schedule
        if len(costs)<2 or combined[1]>self.limit:
            raise ValueError(f'no eligible complete W4 prefix fits {self.limit} aligned weight bytes; quotes={combined}')
        n=0
        if len(costs)>=3:
            if costs[2]-costs[1]!=32*self.stage_bytes:
                raise ValueError('native W6-W4 delta differs from manifest stage cost')
            n=min(32,(self.limit-combined[1])//self.stage_bytes)
        chosen=sorted(self.order[:n])
        quote=costs[1]+n*self.stage_bytes
        decision=dict(prefix=2 if not n else 3 if n==32 else None,
                      w6_layers=chosen,layer_stage_bytes=self.stage_bytes,packet_quote=quote)
        return quote,decision,block_schedule(self.layers,state,chosen)


def check_layer_profile(a,*,cohort,bounded_history=False):
    from .repaired_envelope import DEMAND_TABLE
    if (a.model!='mistral-repaired' or cohort or (getattr(a,'history_verify',False) and not bounded_history)
            or a.aligned_read_budget_bytes is None or sorted(a.eligible_prefixes or [])!=[2,3]
            or not getattr(a,'embedding_row_index',None) or not getattr(a,'extent_reads',False)
            or getattr(a,'trusted_demand_sha256',None)!=DEMAND_TABLE):
        raise ValueError('layer spread requires single-stream repaired Mistral, sealed extent and row sources, '
                         'explicit W4/W6 read budget and no speculative decoding')
