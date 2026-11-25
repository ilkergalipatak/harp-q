"""Frozen paired order and user-visible metrics for the long Mistral row study."""
from statistics import median

PROMPTS=(
    'On the first morning of the expedition, the team reached a narrow bridge over the river. On the far bank they could see',
    'A database engineer is reviewing a slow query. The table has millions of rows, but the application only needs the five most recent records. The first thing to check is',
)


def cases():
    pairs=((0,2),(1,4),(1,2),(0,4))
    return [(i,h,rep,lane) for rep in (0,1) for i,h in (pairs if rep==0 else pairs[::-1])
            for lane in (('resident','reinvest') if (i+(h==4)+rep)%2==0 else ('reinvest','resident'))]


def clock_metrics(start,events,tokens):
    if (len(events)!=len(tokens) or not 1<=len(tokens)<=32 or 2 in tokens[:-1]
            or (len(tokens)<32 and tokens[-1]!=2)):
        raise ValueError('incomplete or overlong greedy stream')
    prev=start;gaps=[]
    for i,(p,t,stamp) in enumerate(events,1):
        if p!=i or t!=tokens[i-1] or not 0<=t<32000 or not stamp>prev:
            raise ValueError('events differ from emitted stream or clock')
        gaps.append(stamp-prev);prev=stamp
    return dict(first=gaps[0],last=prev-start,gap=median(gaps[1:]) if len(tokens)>1 else None)


def decision(gains):
    if len(gains)!=4:raise ValueError('expected two prompts and two paired repetitions')
    full=all(g is not None for g in gains)
    center=median(gains) if full else None
    return dict(paired=gains,median=center,passed=bool(full and min(gains)>0 and center>=.05))


def expected_history(prompt,tokens):
    return [prompt[i:i+8] for i in range(0,len(prompt),8)]+[[t] for t in tokens[:-1]]
