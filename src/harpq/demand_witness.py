"""Decode the synchronous native sample probe's strace; reject ambiguous model accesses."""
from pathlib import Path
from itertools import accumulate
import re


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
