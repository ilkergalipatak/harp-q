"""Past-only proposals for a single greedy Mistral request; the target decides every ID."""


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


def bounded_draft(history, remaining):
    if type(remaining) is not int or remaining < 1:
        raise ValueError('no remaining output slots')
    return propose(history)[:remaining-1]


def verify_greedy(draft, target):
    """Return committed tokens and accepted proposal count (including accepted EOS)."""
    if (len(draft)>3 or len(target)!=len(draft)+1 or
            any(type(x) is not int or not 0<=x<32000 for x in (*draft,*target))):
        raise ValueError('expected one target decision per speculative input column')
    for i, token in enumerate(draft):
        if token!=target[i]:
            return target[:i+1],i
        if token==2:
            return target[:i+1],i+1
    return target[:],len(draft)


def stream_verified(prompt, first, limit, advance, crop, emit, allow_draft=lambda:True):
    """Single greedy request, fixed target. Only real output IDs are added to the draft history."""
    if (not prompt or type(limit) is not int or limit<1 or type(first) is not int or not 0<=first<32000):
        raise ValueError('invalid verified stream')
    tokens=[first];emit(first)
    stats=dict(decode_passes=0,proposed=0,accepted=0)
    while len(tokens)<limit and tokens[-1]!=2:
        draft=bounded_draft(prompt+tokens,limit-len(tokens))
        if draft and not allow_draft():draft=[]
        stats['proposed']+=len(draft)
        target=advance([tokens[-1],*draft])
        if target is None and draft:
            # Optional precision was lost. Re-evaluate only the real input; publish no trial ID.
            crop(len(prompt)+len(tokens)-1)
            draft=[];stats['decode_passes']+=1
            target=advance([tokens[-1]])
        chosen,matched=verify_greedy(draft,target)
        # The newest emitted token has not itself been consumed by the target yet.
        crop(len(prompt)+len(tokens)+len(chosen)-1)
        stats['decode_passes']+=1;stats['accepted']+=matched
        if len(chosen)==matched:stats['accepted_eos']=True
        tokens.extend(chosen)
        for token in chosen:emit(token)
    return tokens,stats


def committed_groups(prompt, tokens, trace, limit):
    """Offline reconstruction from output events, not worker-provided positions or lengths."""
    if not tokens or len(tokens)>limit or 2 in tokens[:-1] or (len(tokens)<limit and tokens[-1]!=2):
        raise ValueError('incomplete response')
    pos=len(prompt);i=1;widths=[];positions=[]
    for g in trace:
        if i>=len(tokens):raise ValueError('group after stop')
        draft=bounded_draft(prompt+tokens[:i],limit-i)
        emitted,count=verify_greedy(draft,g['target'])
        if (g!=dict(prior=pos,trial=pos+1+len(draft),keep=pos+len(emitted),draft=draft,
                    target=g['target'],emitted=emitted,accepted=count) or emitted!=tokens[i:i+len(emitted)]):
            raise ValueError('unverified proposal or KV position')
        i+=len(emitted);pos+=len(emitted);widths.append(1+len(draft));positions.append(pos)
    if i!=len(tokens):raise ValueError('missing decode groups')
    return widths,positions


def replay_lookup(prompt,tokens,*,limit=None):
    """Score against an already measured greedy trajectory; only the verifier sees future IDs."""
    if not prompt or not tokens or 2 in tokens[:-1] or any(type(v) is not int or not 0<=v<32000 for v in [*prompt,*tokens]):
        raise ValueError('expected a nonempty, valid greedy trajectory')
    if limit is None:limit=len(tokens)
    if type(limit) is not int or limit<len(tokens) or (len(tokens)<limit and tokens[-1]!=2):
        raise ValueError('trajectory did not terminate at EOS or the requested limit')
    # The draft can see the requested output cap, not the future early-stop position.
    history=list(prompt)+tokens[:1];i=1;groups=[]
    while i<len(tokens):
        draft=bounded_draft(history,limit-i)
        matched=0
        for proposed,actual in zip(draft,tokens[i:]):
            if proposed!=actual:break
            matched+=1
        emitted=tokens[i:i+matched+1]
        groups.append(dict(proposed=draft,accepted=matched,emitted=emitted))
        i+=len(emitted);history.extend(emitted)
    return dict(groups=groups,serial_passes=len(tokens)-1,predicted_passes=len(groups),
                proposed=sum(len(g['proposed']) for g in groups),accepted=sum(g['accepted'] for g in groups))


PANEL_ROWS=tuple(range(3,64,8))


def confirmation_cases():
    return [(row,lane,'A') for i,row in enumerate(PANEL_ROWS)
            for lane in (('verify','serial') if i%2 else ('serial','verify'))]


def panel_layout(records):
    """Infer active rows from actual stopping positions, not from the native worker's traffic log."""
    lengths={r:len(records[str(r)]['tokens']) for r in PANEL_ROWS}
    return ([('prompt',list(PANEL_ROWS),p) for p in range(1,17)]+
            [('decode',[r for r in PANEL_ROWS if lengths[r]>=j],15+j) for j in range(2,max(lengths.values())+1)])


def panel_summary(records):
    """Offline opportunity on separately generated trajectories; this is not measured acceleration."""
    from .memory_envelope import sustained_stop
    if set(records)!={str(i) for i in PANEL_ROWS}:raise ValueError('incomplete fixed panel')
    rows={}
    for i in PANEL_ROWS:
        r=records[str(i)];tokens=r['tokens']
        if len(r['prompt'])!=16:raise ValueError('wrong prompt length')
        stop=sustained_stop(tokens);s=replay_lookup(r['prompt'],tokens,limit=32)
        rows[str(i)]=dict(tokens=len(tokens),stop=stop,**{k:v for k,v in s.items() if k!='groups'},
                          saved=s['serial_passes']-s['predicted_passes'])
    serial=sum(r['serial_passes'] for r in rows.values());saved=sum(r['saved'] for r in rows.values())
    return dict(rows=rows,output_tokens=sum(r['tokens'] for r in rows.values()),serial_passes=serial,saved_passes=saved,
                follow_up=serial>0 and 10*saved>=serial and sum(r['saved']>=3 for r in rows.values())>=4)
