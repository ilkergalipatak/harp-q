"""Common, batch-one request and parent-observed streaming clock. All times CLOCK_MONOTONIC ns."""


def paired_design():
    """32 fixed rows/source × two budgets × two histories × three counterbalanced repeats."""
    pairs=[]
    for rep in range(3):
        # Coprime stride permutes 32 rows; repeats do not all start on the same text.
        for k in range(32):
            i=(13*k+7*rep)%32
            for pi,panel in enumerate(('wiki','play')):
                for bi,gib in enumerate((2,4)):
                    for mi,mode in enumerate(('common','own')):
                        first=(i+rep+pi+bi+mi)%2
                        arms=('harp','q4') if first else ('q4','harp')
                        pairs.append((panel,gib,mode,2*i,rep,arms))
    return pairs


def decode_request(data,mode):
    values=list(map(int,data.split()))
    if not values or mode not in ('own','common'):raise ValueError('invalid mode or empty request')
    h,*ids=values
    if (not (1<=h<=32 or h==48) or len(ids)!=16+(h-1 if mode=='common' else 0)
            or not all(0<=i<32000 for i in ids)):
        raise ValueError('invalid prompt, horizon or reference tokens')
    return h,ids[:16],ids[16:]


def encode_request(row,horizon,mode):
    data=' '.join(map(str,[horizon,*row[:16+(horizon-1 if mode=='common' else 0)]]))
    decode_request(data,mode)
    return data


def score_events(launch,events,request,mode):
    horizon,prompt,fixed=decode_request(request,mode)
    if not 2<=len(events)<=horizon+1:raise ValueError('wrong event count')
    prev_sent=prev_recv=launch
    inputs=[];tokens=[];arrivals=[];stop=None
    for j,(line,recv) in enumerate(events):
        fields=line.split()
        if not fields or (fields[0],len(fields))!=(('READY',2) if j==0 else ('TOKEN',5)):
            raise ValueError('invalid stream record')
        sent=int(fields[-1])
        if not prev_sent<=sent<=recv or not prev_recv<=recv:raise ValueError('impossible monotonic timestamps')
        if j>1 and prev_recv>=sent:raise ValueError('previous token not observed live before next emission')
        prev_sent,prev_recv=sent,recv
        if j==0:continue
        step,fed,predicted=map(int,fields[1:4])
        expected=prompt[-1] if j==1 else (tokens[-1] if mode=='own' else fixed[j-2])
        if stop or step!=j-1 or fed!=expected or not 0<=predicted<32000:raise ValueError('history mismatch')
        tokens.append(predicted);inputs.append(fed);arrivals.append(recv)
        if mode=='own' and predicted==2:stop='eos'
        elif j==horizon:stop='horizon'
        elif mode=='common' and fixed[j-1]==2:stop='reference_eos'
    if stop is None:raise ValueError('short stream without EOS')
    return dict(tokens=tokens,last_inputs=inputs,stop=stop,ttft_ns=arrivals[0]-launch,
                decode_ns=[b-a for a,b in zip(arrivals,arrivals[1:])])
