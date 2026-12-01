"""Frozen delayed-pair pilot: parent arrival clocks, not child compute timings."""
from .mc1_delayed import verify

QUAL='3764808531691191420ad51c9f541f18e6448bef07dc5c2070ee88ce1481de40'
RECEIPTS='6467e36ca99815a2f51fb0dffbb8f1f42f79e0eae9372170976921b5eea8eae8'


def timing(raw,wire,policy,*,mixed=False):
    verify(raw,wire,policy,mixed=mixed)
    ready=raw['events'][1][1];starts=(ready,raw['writes'][1][1]);arrivals=[[],[]]
    for line,rx in raw['events']:
        fields=line.split()
        if fields[0]=='TOKEN':arrivals[int(fields[1])].append(rx)
    gaps=[[b-a for a,b in zip(seq,seq[1:])] for seq in arrivals]
    first=[seq[0]-t for seq,t in zip(arrivals,starts)]
    if min(first)<=0 or any(n<0 for seq in gaps for n in seq):raise ValueError('invalid parent arrivals')
    return dict(makespan_ns=max(seq[-1] for seq in arrivals)-ready,ttft_ns=first,
                completion_ns=[seq[-1]-t for seq,t in zip(arrivals,starts)],
                itl_ns=gaps,first_lane_stall_ns=gaps[0][1],release_ns=starts[1]-ready)


def gate(pairs):
    if len(pairs)!=2 or any(len(row)!=4 or any(type(n)!=int or n<=0 for n in row) for row in pairs):
        raise ValueError('expected two matched prompt orders, four durations each')
    s,p,first,shared=map(sum,zip(*pairs,strict=True))
    mean_ok=10*p<=9*s;both=all(row[1]<row[0] for row in pairs);fair=10*shared<=11*first
    return dict(makespan_ratio=p/s,first_completion_ratio=shared/first,order_wins=sum(row[1]<row[0] for row in pairs),
                mean_pass=mean_ok,both_orders_pass=both,first_completion_pass=fair,passes=mean_ok and both and fair)
