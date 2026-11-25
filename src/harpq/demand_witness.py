"""Decode the synchronous native sample probe's strace; reject ambiguous model accesses."""
from pathlib import Path
from itertools import accumulate
from statistics import median
import re
from .memory_envelope import sustained_stop


def _reads(lines, weights, metadata):
    root=str(Path(weights))+'/'
    seen=set();packets=[]
    for line in lines:
        if line.startswith('io_uring_enter('):raise ValueError('unexpected async reads in CPU sample')
        if root not in line:continue
        m=re.fullmatch(r'pread64\(\d+<'+re.escape(root)+r'([^/>]+)>, .*, (\d+), (\d+)\) = (\d+)',line)
        if not m or m[2]!=m[4] or int(m[2])<=0:raise ValueError('unaccounted or short model read')
        name=m[1]
        if name in metadata:seen.add(name)
        elif name.endswith('.pack'):packets.append((name,int(m[3]),int(m[2])))
        else:raise ValueError('unexpected model file')
    if seen!=metadata:raise ValueError('incomplete metadata trace')
    return packets


def sample_reads(lines, weights):
    return _reads(lines,weights,{'manifest.json','index.bin','demand.sha256'})


def full_scan_reads(lines, weights, sizes):
    packets=_reads(lines,weights,{'manifest.json','index.bin'})
    ends=dict.fromkeys(sizes,0)
    for name,offset,count in packets:
        if name not in sizes or offset!=ends[name] or count!=min(65536,sizes[name]-offset):
            raise ValueError('noncanonical full pack scan')
        ends[name]+=count
    if ends!=sizes:raise ValueError('incomplete full pack scan')
    return dict(reads=len(packets),bytes=sum(ends.values()))


def opening_pair(modes):
    """Positive paired difference means the latter mode reached that output earlier."""
    if set(modes)!={'eager','fast','demand'}:raise ValueError('incomplete opening contrast')
    times={}
    for key,row in modes.items():
        ns=[row['launch_to_token_ns'],*row['decode_ns']]
        if len(ns)!=4 or len(row['tokens'])!=4 or row['tokens']!=modes['eager']['tokens'] or any(
                type(t) is not int or t<=0 for t in ns):raise ValueError('incompatible output trajectories')
        times[key]=list(accumulate(ns))
    def diff(a,b):return [x-y for x,y in zip(times[a],times[b],strict=True)]
    return dict(portable_minus_fast_ns=diff('eager','fast'),fast_minus_demand_ns=diff('fast','demand'),
                completion_ns={k:v[-1] for k,v in times.items()})


def long_pair(fast,demand):
    tokens=fast['tokens']
    stop=sustained_stop(tokens)
    if tokens!=demand['tokens']:raise ValueError('different greedy continuations')
    spans=[[row['launch_to_token_ns'],*row['decode_ns']] for row in (fast,demand)]
    if any(len(ns)!=len(tokens) or any(type(t) is not int or t<=0 for t in ns) for ns in spans):
        raise ValueError('missing token endpoints')
    delta=[a-b for a,b in zip(*(accumulate(ns) for ns in spans),strict=True)]
    return dict(stop=stop,fast_minus_demand_ns=delta,completion_ns=[sum(ns) for ns in spans],
                first_fast_ahead=next((i for i,d in enumerate(delta,1) if d<0),None))


def weight_traffic(steps):
    aligned=sum(s['ssd_physical'] for s in steps)
    logical=sum(s['ssd_logical'] for s in steps)
    if not 0<logical<=aligned:raise ValueError('need a nonempty, valid physical/logical read plan')
    return dict(aligned_bytes=aligned,logical_bytes=logical,h2d_bytes=sum(s['weight_h2d'] for s in steps),
                aligned_per_logical=aligned/logical)


def scoped_reads(steps,forward_reads,io):
    """Do not substitute useful H2D bytes or post-ready deltas for lifetime Linux reads."""
    if (len(io)<2 or not steps or len(steps)!=len(forward_reads) or
            any(type(x) is not int or x<0 for x in [*io,*forward_reads]) or io!=sorted(io)):
        raise ValueError('missing or invalid Linux read counters')
    logical=aligned=0
    for s,b in zip(steps,forward_reads,strict=True):
        l,p=s['ssd_logical'],s['ssd_physical']
        if type(l) is not int or type(p) is not int or not 0<=l<=p<=b:
            raise ValueError('inconsistent packet and forward reads')
        logical+=l;aligned+=p
    forward=sum(forward_reads);other=io[-1]-io[0]-forward
    if not logical or other<0:raise ValueError('no useful reads or inconsistent endpoint')
    return dict(logical=logical,aligned=aligned,setup=io[0],forward_blocks=forward,other_after_ready=other,
                process=io[-1],packet_ratio=aligned/logical,process_ratio=io[-1]/logical,
                packet_le_1p2=5*aligned<=6*logical,process_le_1p2=5*io[-1]<=6*logical)


def response32_contrast(rows):
    lanes=('fast','serial','helper')
    if set(rows)!=set(lanes):raise ValueError('missing sustained policy')
    tokens=rows['fast']['tokens']
    stop=sustained_stop(tokens)
    times={};warm={}
    for lane in lanes:
        row=rows[lane];ns=[row['launch_to_token_ns'],*row['decode_ns']]
        if row['tokens']!=tokens or len(ns)!=len(tokens) or any(type(v) is not int or v<=0 for v in ns):
            raise ValueError('different or incomplete token history')
        times[lane]=list(accumulate(ns));warm[lane]=median(ns[1:]) if len(ns)>1 else None
    first=lambda a,b:next((i for i,(x,y) in enumerate(zip(times[a],times[b],strict=True),1) if x<y),None)
    return dict(stop=stop,cumulative_ns=times,warm_median_ns=warm,completion_ns={k:times[k][-1] for k in lanes},
                first_fast_ahead_of_helper=first('fast','helper'),first_fast_ahead_of_serial=first('fast','serial'),
                earliest_by_token=[[k for k in lanes if times[k][i]==min(times[j][i] for j in lanes)] for i in range(len(tokens))],
                helper_decode_reduction_pct=(1-warm['helper']/warm['serial'])*100 if len(tokens)>1 else None)
