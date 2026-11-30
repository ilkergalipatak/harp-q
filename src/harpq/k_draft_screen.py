"""Causal prompt-history lookup: count target sweeps, never infer latency from this replay."""


def draft(history):
    """At most two observed continuations of the most recent disjoint matching bigram."""
    end=len(history)-2
    for start in range(end-3,-1,-1):
        if history[start:start+2]==history[end:]:
            return history[start+2:min(end,start+4)]
    return []


def screen(prompt,tokens):
    if (len(prompt)<2 or not tokens or 2 in tokens[:-1] or
            any(type(t) is not int or not 0<=t<32000 for seq in (prompt,tokens) for t in seq)):
        raise ValueError("one real, non-padded greedy sequence required")
    history=list(prompt)+[tokens[0]]  # first selection already paid for by prefill
    i=1;calls=offered=accepted=failed=0
    while i<len(tokens):
        proposal=draft(history)[:len(tokens)-i-1]  # reserve the target's exact next decision
        calls+=1;offered+=len(proposal)
        n=0
        for pred in proposal:
            if pred!=tokens[i+n]:
                failed+=1
                break
            n+=1
        # Verify the matching draft prefix and commit one target-selected bonus/correction.
        history.extend(tokens[i:i+n+1]);i+=n+1;accepted+=n
    return dict(warm_tokens=len(tokens)-1,traversals=calls,saved=accepted,offered=offered,
                first_mismatches=failed,ideal_sweep_reduction=(accepted/(len(tokens)-1) if len(tokens)>1 else None))
