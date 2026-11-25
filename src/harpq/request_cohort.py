"""Bounded offline requests; their only shared state is immutable weights and the packet cache."""
from .prompt_windows import prompt_windows


def groups_by_length(lengths, width):
    if (type(width) is not int or not 1 <= width <= 8 or not 1 <= len(lengths) <= 8
            or any(type(n) is not int or n < 1 for n in lengths)):
        raise ValueError("expected one to eight nonempty requests and a width in 1..8")
    buckets = {}
    for i, n in enumerate(lengths):
        buckets.setdefault(n, []).append(i)
    return [tuple(bucket[i:i+width]) for bucket in buckets.values()
            for i in range(0, len(bucket), width)]


def projection_rows(shape, cols, prefill, cohort):
    if len(shape) != 3 or shape[2] != cols:
        raise ValueError("invalid activation geometry")
    batch, time, _ = shape
    if (batch < 1 or time < 1 or batch * time > (8 if prefill else 1)
            or (batch != 1 and not cohort)):
        raise ValueError("activation exceeds enabled row budget")
    return batch * time


def live_rows(members, tokens, eos):
    if len(members) != len(tokens):
        raise ValueError("missing independent token decision")
    indices = [i for i, token in enumerate(tokens) if token != eos]
    return indices, tuple(members[i] for i in indices)


def generate_cohort(net, state, order, prompts, *, width, prompt_rows, new_tokens,
                    limit, eos, emit, observe=None, read_policy=None):
    """Visit each group once per decode round. No padding, cross-request KV or speculative reads."""
    import torch
    from transformers.cache_utils import DynamicCache
    groups = groups_by_length([len(p) for p in prompts], width)
    if type(prompt_rows) is not int or not 1 <= prompt_rows <= 8:
        raise ValueError("invalid per-request prefill width")
    plans = [(members,prompt_windows(len(prompts[members[0]]),min(prompt_rows,8//len(members)),
                                     new_tokens,limit)) for members in groups]
    tokens = [[] for _ in prompts]
    def forward(members, x, cache, position, phase):
        state.names.clear(); state.counts.clear()
        def evaluate():return net(input_ids=x, past_key_values=cache, use_cache=True)
        r = (evaluate() if read_policy is None else
             read_policy.run(state.session,state,phase,members,x.shape[1],evaluate))
        if (r.past_key_values is not cache or cache.get_seq_length()!=position or
                state.names!=order or not r.logits.is_cuda or r.logits.shape[:2]!=x.shape):
            raise RuntimeError("incomplete independent-row forward")
        if observe is not None:
            observe(phase,members,position,r.logits,cache)
        return r.logits[:, -1].argmax(dim=-1,keepdim=True)

    def select(members, nxt, cache, position):
        chosen = nxt.flatten().tolist()
        for request, token in zip(members,chosen,strict=True):
            tokens[request].append(token)
            emit(request,token)
        keep, active = live_rows(members,chosen,eos)
        if not active or len(tokens[active[0]])==new_tokens:
            return None
        if len(active) != len(members):
            idx=torch.tensor(keep,device=nxt.device)
            cache.batch_select_indices(idx)
            nxt=nxt.index_select(0,idx)
        return active,nxt,cache,position

    pending=[]
    old_cohort=getattr(state,'cohort_rows',False)
    try:
        state.cohort_rows=True
        for members, spans in plans:
            cache=DynamicCache()
            ids=torch.tensor([prompts[i] for i in members],device='cuda')
            for lo,hi in spans:
                nxt=forward(members,ids[:,lo:hi],cache,hi,'prompt')
            group=select(members,nxt,cache,hi)
            if group is not None:pending.append(group)
        while pending:
            following=[]
            for members,x,cache,pos in pending:
                nxt=forward(members,x,cache,pos+1,'decode')
                group=select(members,nxt,cache,pos+1)
                if group is not None:following.append(group)
            pending=following
    finally:
        state.cohort_rows=old_cohort
    return tokens
