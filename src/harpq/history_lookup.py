"""Offline headroom probe. No speculative execution or speed claim."""


def propose(history):
    """Copy ≤3 past tokens following a prior, disjoint match of the current 2..4-token suffix."""
    for width in range(min(4,len(history)//2),1,-1):
        boundary=len(history)-width
        # At least one successor strictly before the current suffix is required.
        for end in range(boundary-1,width-1,-1):
            if history[end-width:end]==history[boundary:]:
                draft=list(history[end:min(end+3,boundary)])
                return draft[:draft.index(2)+1] if 2 in draft else draft
    return []


def replay_lookup(prompt,tokens):
    """Score against an already measured greedy trajectory; only the verifier sees future IDs."""
    if not prompt or not tokens or 2 in tokens[:-1] or any(type(v) is not int or not 0<=v<32000 for v in [*prompt,*tokens]):
        raise ValueError('expected a nonempty, valid greedy trajectory')
    # First token comes from ordinary prefill. Each later group can also emit a target correction/bonus.
    history=list(prompt)+tokens[:1];i=1;groups=[]
    while i<len(tokens):
        draft=propose(history)[:len(tokens)-i-1]
        matched=0
        for proposed,actual in zip(draft,tokens[i:]):
            if proposed!=actual:break
            matched+=1
        emitted=tokens[i:i+matched+1]
        groups.append(dict(proposed=draft,accepted=matched,emitted=emitted))
        i+=len(emitted);history.extend(emitted)
    return dict(groups=groups,serial_passes=len(tokens)-1,predicted_passes=len(groups),
                proposed=sum(len(g['proposed']) for g in groups),accepted=sum(g['accepted'] for g in groups))
